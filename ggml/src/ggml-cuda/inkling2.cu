#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "inkling2.cuh"
#include "convert.cuh"
#include "cp-async.cuh"
#include "fusion.cuh"
#include "norm.cuh"

#include <initializer_list>

// the fused kernels keep the operation order of the unfused graph where it is cheap to do so,
// __fmul_rn/__fadd_rn stop the compiler from contracting a separate MUL and ADD into one FMA

static __global__ void situ_f32(
        const float * gate, const float * up, float * dst, const int ne0, const int ne1, const int ne2, const int64_t nrows,
        const int64_t g_s1, const int64_t g_s2, const int64_t g_s3, const int64_t u_s1, const int64_t u_s2, const int64_t u_s3,
        const float s0, const float b0, const float s1, const float b1, const float s2, const float b2, const float s3, const float b3) {
    ggml_cuda_pdl_lc();
    const int i0 = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i0 >= ne0) {
        return;
    }

    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / ((int64_t) ne1*ne2);

        const float g = gate[i3*g_s3 + i2*g_s2 + i1*g_s1 + i0];
        const float u = up  [i3*u_s3 + i2*u_s2 + i1*u_s1 + i0];

        const float act = s1*tanhf(s0*g + b0) + b1;
        const float sig = 1.0f/(1.0f + expf(-g));
        const float lin = s3*tanhf(s2*u + b2) + b3;

        dst[row*ne0 + i0] = __fmul_rn(__fmul_rn(act, sig), lin);
    }
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst) {
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->nb[0] == sizeof(float) && up->nb[0] == sizeof(float) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, dst));

    const int64_t ne0   = gate->ne[0];
    const int64_t nrows = ggml_nrows(gate);

    const int  block_size = 256;
    const dim3 grid((ne0 + block_size - 1)/block_size, std::min<int64_t>(nrows, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(situ_f32, params,
            (const float *) gate->data, (const float *) up->data, (float *) dst->data, (int) ne0, (int) gate->ne[1], (int) gate->ne[2], nrows,
            (int64_t) (gate->nb[1]/sizeof(float)), (int64_t) (gate->nb[2]/sizeof(float)), (int64_t) (gate->nb[3]/sizeof(float)),
            (int64_t) (up->nb[1]/sizeof(float)), (int64_t) (up->nb[2]/sizeof(float)), (int64_t) (up->nb[3]/sizeof(float)),
            s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
}

// one thread per (channel, run of tokens of one sequence). the last K columns of x stay in registers, right-aligned in
// M = GGML_CUDA_SHORT_CONV_MAX_K slots with zero weights in front, so K needs no template and the sums keep their order.
// a thread reads cur at a token before it writes dst there and never again, so dst may be cur itself when a thread has
// the whole sequence
template <bool has_dyn, bool has_res>
static __global__ void short_conv_f32(const ggml_cuda_short_conv_args a) {
    ggml_cuda_pdl_lc();
    constexpr int M = GGML_CUDA_SHORT_CONV_MAX_K;

    const int K  = a.K;
    const int K1 = K - 1;
    const int c  = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (c >= a.C) {
        return;
    }

    float w[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        w[m] = m >= M - K ? a.w[c*K + m - (M - K)] : 0.0f;
    }

    const int n_runs = (a.Ts + a.run - 1)/a.run;
    for (int r = blockIdx.y; r < a.S*n_runs; r += gridDim.y) {
        const int s  = r / n_runs;
        const int t0 = (r - s*n_runs)*a.run;
        const int t1 = min(t0 + a.run, a.Ts);

        const float * pc = a.past + c*a.past_s1 + s*a.past_s2;
        const float * xc = a.cur + (int64_t) s*a.Ts*a.C + c;

        // x[M - K + k] is column ts + k of [past; cur^T]
        float x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = t0 + m - (M - K);
            x[m] = j < 0 ? 0.0f : j < K1 ? pc[j] : xc[(int64_t) (j - K1)*a.C];
        }

        for (int ts = t0; ts < t1; ++ts) {
            const int64_t t = (int64_t) s*a.Ts + ts;

            x[M - 1] = xc[(int64_t) ts*a.C];

            float y = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y += x[m]*w[m];
            }

            if constexpr (has_dyn) {
                const float * d = a.dyn + t*a.dyn_s1 + (c / (a.C / a.n_heads))*K;
#pragma unroll
                for (int lag = 0; lag < M; ++lag) {
                    if (lag < K) {
                        y = __fadd_rn(y, __fmul_rn(x[M - 1 - lag], d[lag]));
                    }
                }
            }

            float o = a.scale*__fadd_rn(x[M - 1], y) + a.bias;
            if constexpr (has_res) {
                o = __fadd_rn(a.res[t*a.C + c], o);
            }
            a.dst[t*a.C + c] = o;

#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }

            // x now holds the K - 1 columns that end at token ts: the conv state of slot Ts - 1 - ts, if it is kept
            if (ts >= a.Ts - a.kw) {
                float * st = a.state + (a.Ts - 1 - ts)*a.state_slot_s + c*a.state_ch_s + s*a.state_seq_s;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    if (m >= M - K) {
                        st[m - (M - K)] = x[m];
                    }
                }
            }
        }
    }
}

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_args & a) {
    GGML_ASSERT(a.K >= 2 && a.K <= GGML_CUDA_SHORT_CONV_MAX_K);

    const int  block_size = 128;
    const int  n_runs     = (a.Ts + a.run - 1)/a.run;
    const dim3 grid((a.C + block_size - 1)/block_size, std::min(a.S*n_runs, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    if (a.dyn) {
        if (a.res) {
            ggml_cuda_kernel_launch(short_conv_f32<true, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(short_conv_f32<true, false>, params, a);
        }
    } else {
        if (a.res) {
            ggml_cuda_kernel_launch(short_conv_f32<false, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(short_conv_f32<false, false>, params, a);
        }
    }
}

// ggml_cuda_memcpy_1 is not used here: its __restrict__ pointers give read-only loads, which are not safe with PDL
template <int VEC>
static __device__ __forceinline__ void depth_mix_load(float (&v)[VEC], const float * x) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    if constexpr (VEC == 4) {
        const float4 x4 = *(const float4 *) x;
        v[0] = x4.x;
        v[1] = x4.y;
        v[2] = x4.z;
        v[3] = x4.w;
    } else {
        v[0] = x[0];
    }
}

// the VEC elements are stride apart, they take one access only when they are adjacent
template <int VEC>
static __device__ __forceinline__ void depth_mix_store(float * x, const float (&v)[VEC], const int stride) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    if constexpr (VEC == 4) {
        if (stride == 1) {
            *(float4 *) x = make_float4(v[0], v[1], v[2], v[3]);
            return;
        }
    }
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
        x[j*stride] = v[j];
    }
}

// one block per (query, token): the dot products of the B stack rows and of cur with the query, the softmax over the
// B + 1 rows and the weighted sum; the norm of cur is a scale of its dot product
// a thread takes VEC adjacent elements per access, VEC = 4 needs n % 4 == 0 and 16 byte aligned rows
template <int block_size, int VEC>
static __global__ void depth_mix_f32(
        const float * stack, const float * cur, const float * query, float * dst, const int n, const int B, const int Q,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1, const int64_t query_s1,
        const bool norm_cur, const float eps, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;
    constexpr int NW  = block_size/WARP_SIZE;

    const int q    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float * qv = query + q*query_s1;
    const float * st = stack + t*stack_s2;
    const float * xc = cur   + t*cur_s1;

    // [0, B): the stack rows, MAX: cur, MAX + 1: the sum of squares of cur
    float acc[MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        acc[r] = 0.0f;
    }

    ggml_cuda_pdl_sync();

    for (int i = tid*VEC; i < n; i += block_size*VEC) {
        float qi[VEC];
        depth_mix_load(qi, qv + i);
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    acc[r] += si[j]*qi[j];
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            acc[MAX]     += xi[j]*qi[j];
            acc[MAX + 1] += xi[j]*xi[j];
        }
    }

    __shared__ float s_acc[NW][MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = warp_reduce_sum(acc[r]);
            if (lane == 0) {
                s_acc[warp][r] = acc[r];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                acc[r] += s_acc[w][r];
            }
        }
    }

    const float sc = norm_cur ? rsqrtf(acc[MAX + 1]/n + eps) : 1.0f;

    float mx = scale*(sc*acc[MAX]);
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = scale*acc[r];
            mx = fmaxf(mx, acc[r]);
        }
    }

    float p_cur = expf(scale*(sc*acc[MAX]) - mx);
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = expf(acc[r] - mx);
            sum += acc[r];
        }
    }
    sum += p_cur;

    const float inv = 1.0f/sum;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        acc[r] *= inv;
    }
    p_cur *= inv*sc;

    for (int i = tid*VEC; i < n; i += block_size*VEC) {
        float o[VEC] = {0.0f};
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    o[j] += acc[r]*si[j];
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            o[j] += p_cur*xi[j];
        }

        // dst is [Q, n, T]
        depth_mix_store(dst + ((int64_t) t*n + i)*Q + q, o, Q);
    }
}

// one block per (query, token) and one thread per float4 of the row: the query, the B stack rows and cur are loaded once and kept in registers (MAXB >= B, B <= 8, n <= 3072)
// NORM (Q == 1) also applies the rms_norm * weight that follows the mix; dst is then [n, T] with row stride dst_s1
template <int MAXB, bool NORM>
static __global__ void __launch_bounds__(768) depth_mix_reg_f32(
        const float * stack, const float * cur, const float * query, const float * __restrict__ nw, float * dst,
        const int n, const int B, const int Q, const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1,
        const int64_t query_s1, const int64_t dst_s1, const bool norm_cur, const float eps, const float scale,
        const float out_eps) {
    ggml_cuda_pdl_lc();

    const int q    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int NW   = blockDim.x / WARP_SIZE;
    const int i    = tid*4;
    const bool active = i < n;

    const float * qv = query + q*query_s1;
    const float * st = stack + t*stack_s2;
    const float * xc = cur   + t*cur_s1;

    // the query and the norm weight are model weights: read them before waiting for the previous kernel
    float qi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float wi[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (active) {
        depth_mix_load(qi, qv + i);
        if (NORM) {
            depth_mix_load(wi, nw + i);
        }
    }

    ggml_cuda_pdl_sync();

    // all loads in flight at once
    float si[MAXB][4];
#pragma unroll
    for (int r = 0; r < MAXB; ++r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            si[r][j] = 0.0f;
        }
        if (r < B && active) {
            depth_mix_load(si[r], st + r*stack_s1 + i);
        }
    }
    float xi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        depth_mix_load(xi, xc + i);
    }

    // [0, B): the stack rows, MAXB: cur, MAXB + 1: the sum of squares of cur
    float acc[MAXB + 2];
#pragma unroll
    for (int r = 0; r < MAXB; ++r) {
        acc[r] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[r] += si[r][j]*qi[j];
        }
    }
    acc[MAXB]     = 0.0f;
    acc[MAXB + 1] = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc[MAXB]     += xi[j]*qi[j];
        acc[MAXB + 1] += xi[j]*xi[j];
    }

    __shared__ float s_acc[WARP_SIZE][MAXB + 2];
#pragma unroll
    for (int r = 0; r < MAXB + 2; ++r) {
        if (r < B || r >= MAXB) {
            acc[r] = warp_reduce_sum(acc[r]);
            if (lane == 0) {
                s_acc[warp][r] = acc[r];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < MAXB + 2; ++r) {
        if (r < B || r >= MAXB) {
            acc[r] = 0.0f;
            for (int w = 0; w < NW; ++w) {
                acc[r] += s_acc[w][r];
            }
        }
    }

    const float sc = norm_cur ? rsqrtf(acc[MAXB + 1]/n + eps) : 1.0f;

    float mx = scale*(sc*acc[MAXB]);
#pragma unroll
    for (int r = 0; r < MAXB; ++r) {
        if (r < B) {
            acc[r] = scale*acc[r];
            mx = fmaxf(mx, acc[r]);
        }
    }

    float p_cur = expf(scale*(sc*acc[MAXB]) - mx);
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < MAXB; ++r) {
        if (r < B) {
            acc[r] = expf(acc[r] - mx);
            sum += acc[r];
        }
    }
    sum += p_cur;

    const float inv = 1.0f/sum;
    p_cur *= inv*sc;

    float o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        o[j] = 0.0f;
    }
#pragma unroll
    for (int r = 0; r < MAXB; ++r) {
        if (r < B) {
            const float p = acc[r]*inv;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j] += p*si[r][j];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        o[j] += p_cur*xi[j];
    }

    if (NORM) {
        // rms_norm(o)*w over the whole row: one more block reduction
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ss += o[j]*o[j];
        }
        ss = warp_reduce_sum(ss);
        __syncthreads();  // s_acc is reused
        if (lane == 0) {
            s_acc[warp][0] = ss;
        }
        __syncthreads();
        ss = 0.0f;
        for (int w = 0; w < NW; ++w) {
            ss += s_acc[w][0];
        }
        const float rn = rsqrtf(ss/n + out_eps);
        if (active) {
            float * d = dst + t*dst_s1 + i;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j] = __fmul_rn(o[j]*rn, wi[j]);
            }
            depth_mix_store(d, o, 1);
        }
        return;
    }

    if (active) {
        // dst is [Q, n, T]
        depth_mix_store(dst + ((int64_t) t*n + i)*Q + q, o, Q);
    }
}

// the register kernel applies when one block of n/4 threads covers the row and the 16 byte accesses are aligned
static bool depth_mix_reg_ok(const ggml_tensor * stack, const ggml_tensor * cur, const ggml_tensor * query, const void * dst) {
    const int64_t n = cur->ne[0];
    return n % 4 == 0 && n/4 <= 768 && stack->ne[1] <= 8 && (stack->nb[1] | stack->nb[2] | cur->nb[2] | query->nb[1]) % 16 == 0 &&
        ((uintptr_t) stack->data | (uintptr_t) cur->data | (uintptr_t) query->data | (uintptr_t) dst) % 16 == 0;
}

template <bool NORM>
static void depth_mix_reg_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, const float * nw, float out_eps, float * dst,
        int64_t dst_s1) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    const int  block_size = (int) ((n/4 + WARP_SIZE - 1)/WARP_SIZE*WARP_SIZE);
    const dim3 grid(Q, T, 1);
    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());

    auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, params,
                (const float *) stack->data, (const float *) cur->data, (const float *) query->data, nw, dst,
                (int) n, (int) B, (int) Q,
                (int64_t) (stack->nb[1]/sizeof(float)), (int64_t) (stack->nb[2]/sizeof(float)),
                (int64_t) (cur->nb[2]/sizeof(float)), (int64_t) (query->nb[1]/sizeof(float)), dst_s1,
                norm_cur, eps, scale, out_eps);
    };
    if (B <= 4) {
        launch(depth_mix_reg_f32<4, NORM>);
    } else {
        launch(depth_mix_reg_f32<8, NORM>);
    }
}

void ggml_cuda_op_depth_mix_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, const ggml_tensor * norm_w, float out_eps,
        ggml_tensor * dst) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];

    GGML_ASSERT(B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS && query->ne[1] == 1 && T <= 65535);
    GGML_ASSERT(stack->nb[0] == sizeof(float) && cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float));
    GGML_ASSERT(norm_w->type == GGML_TYPE_F32 && ggml_is_contiguous(norm_w) && norm_w->ne[0] == n && ggml_nrows(norm_w) == 1);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->ne[0] == n && ggml_nrows(dst) == T && ggml_is_contiguous(dst));
    GGML_ASSERT(depth_mix_reg_ok(stack, cur, query, dst->data) && ((uintptr_t) norm_w->data) % 16 == 0);

    depth_mix_reg_launch<true>(ctx, stack, cur, norm_cur, eps, query, scale, (const float *) norm_w->data, out_eps,
            (float *) dst->data, (int64_t) (dst->nb[1]/sizeof(float)));
}

bool ggml_cuda_depth_mix_norm_supported(const ggml_tensor * stack, const ggml_tensor * cur, const ggml_tensor * query,
        const ggml_tensor * norm_w, const ggml_tensor * dst) {
    return query->ne[1] == 1 && depth_mix_reg_ok(stack, cur, query, dst->data) && ((uintptr_t) norm_w->data) % 16 == 0 &&
        norm_w->type == GGML_TYPE_F32 && ggml_is_contiguous(norm_w) && norm_w->ne[0] == cur->ne[0] && ggml_nrows(norm_w) == 1 &&
        dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && dst->ne[0] == cur->ne[0];
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    GGML_ASSERT(B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS);
    GGML_ASSERT(stack->nb[0] == sizeof(float) && cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && dst->ne[0] == Q && dst->ne[1] == n && dst->ne[2] == T);
    GGML_ASSERT(T <= 65535 && Q <= 65535);

    if (depth_mix_reg_ok(stack, cur, query, dst->data)) {
        depth_mix_reg_launch<false>(ctx, stack, cur, norm_cur, eps, query, scale, nullptr, 0.0f, (float *) dst->data, 0);
        return;
    }


    const int  block_size = 192;
    const dim3 grid(Q, T, 1);

    // 16 byte accesses: n, the row strides and the base addresses must be multiples of 4 floats
    const bool use_vec4 = n % 4 == 0 && (stack->nb[1] | stack->nb[2] | cur->nb[2] | query->nb[1]) % 16 == 0 &&
        ((uintptr_t) stack->data | (uintptr_t) cur->data | (uintptr_t) query->data | (uintptr_t) dst->data) % 16 == 0;
    auto kernel = use_vec4 ? depth_mix_f32<block_size, 4> : depth_mix_f32<block_size, 1>;

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(kernel, params,
            (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
            (int) n, (int) B, (int) Q,
            (int64_t) (stack->nb[1]/sizeof(float)), (int64_t) (stack->nb[2]/sizeof(float)),
            (int64_t) (cur->nb[2]/sizeof(float)), (int64_t) (query->nb[1]/sizeof(float)),
            norm_cur, eps, scale);
}

// one block per (rank row, token): the sums of squares of cur and msg and their dot products with the two halves of the row
template <int block_size>
static __global__ void loop_ctrl_down_f32(
        const float * cur, const float * msg, const float * w, float * gate, const int n, const int64_t cur_s0, const int64_t cur_s1,
        const int64_t msg_s0, const int64_t msg_s1, const int64_t w_s1, const int64_t gate_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int r   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const float * xc = cur + t*cur_s1;
    const float * xm = msg + t*msg_s1;
    const float * wr = w   + r*w_s1;

    // the token 0 block prefetches the constant row into L2 while the previous kernel runs, one prefetch per 32 byte sector
    if (t == 0) {
        for (int k = tid*8; k < 2*n; k += block_size*8) {
            ggml_cuda_prefetch_l2(wr + k);
        }
    }

    ggml_cuda_pdl_sync();

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd = make_float2(0.0f, 0.0f);
    for (int i = tid; i < n; i += block_size) {
        const float c = xc[i*cur_s0];
        const float m = xm[i*msg_s0];
        ss.x += c*c;
        ss.y += m*m;
        dd.x += wr[i]*c;
        dd.y += wr[n + i]*m;
    }

    __shared__ float2 s_ss[32];
    __shared__ float2 s_dd[32];
    ss = block_reduce<block_reduce_method::SUM, block_size>(ss, s_ss);
    dd = block_reduce<block_reduce_method::SUM, block_size>(dd, s_dd);

    if (tid == 0) {
        gate[t*gate_s1 + r] = rsqrtf(ss.x/n + eps)*dd.x + rsqrtf(ss.y/n + eps)*dd.y;
    }
}

// one warp per (output channel, token): the gain and forget dot products over the rank and the combine
static __global__ void loop_ctrl_up_f32(
        const float * cur, const float * msg, const float * gate, const float * wg, const float * wf, float * dst,
        const int n, const int rank, const int64_t cur_s0, const int64_t cur_s1, const int64_t msg_s0, const int64_t msg_s1,
        const int64_t gate_s1, const int64_t wg_s1, const int64_t wf_s1, const int64_t dst_s1) {
    ggml_cuda_pdl_lc();
    const int i    = blockIdx.x*blockDim.y + threadIdx.y;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;

    // the token 0 warps prefetch the constant weight rows into L2 while the down kernel runs, one prefetch per 32 byte sector
    if (t == 0 && i < n) {
        for (int k = lane*8; k < rank; k += WARP_SIZE*8) {
            ggml_cuda_prefetch_l2(wg + i*wg_s1 + k);
            ggml_cuda_prefetch_l2(wf + i*wf_s1 + k);
        }
    }

    ggml_cuda_pdl_sync();
    if (i >= n) {
        return;
    }

    const float * gt = gate + t*gate_s1;
    const float   c  = cur[t*cur_s1 + i*cur_s0];
    const float   m  = msg[t*msg_s1 + i*msg_s0];

    float g = 0.0f;
    float f = 0.0f;
    for (int k = lane; k < rank; k += WARP_SIZE) {
        const float x = gt[k];
        g += wg[i*wg_s1 + k]*x;
        f += wf[i*wf_s1 + k]*x;
    }
    g = warp_reduce_sum(g);
    f = warp_reduce_sum(f);

    if (lane == 0) {
        const float a = __fsub_rn(c, __fmul_rn(tanhf(f), c));
        dst[t*dst_s1 + i] = __fadd_rn(a, __fmul_rn(tanhf(g), m));
    }
}

// the strides in elements between the channels and the tokens of x, which is [n, T] or [1, n, T]
static void loop_ctrl_strides(const ggml_tensor * x, const int64_t n, const int64_t T, int64_t & s0, int64_t & s1) {
    const int d = x->ne[0] == n && x->ne[1] == T ? 0 : 1;
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[d] == n && x->ne[d + 1] == T && ggml_nelements(x) == n*T);
    GGML_ASSERT(x->nb[d] % sizeof(float) == 0 && x->nb[d + 1] % sizeof(float) == 0);
    s0 = x->nb[d]/sizeof(float);
    s1 = x->nb[d + 1]/sizeof(float);
}

void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst) {
    const int64_t n    = dst->ne[0];
    const int64_t T    = dst->ne[1];
    const int64_t rank = w_down->ne[1];

    GGML_ASSERT(gate->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(w_down->ne[0] == 2*n && w_gain->ne[0] == rank && w_forget->ne[0] == rank && w_gain->ne[1] == n && w_forget->ne[1] == n);
    GGML_ASSERT(T <= GGML_CUDA_LOOP_CTRL_MAX_TOKENS);

    int64_t cur_s0, cur_s1, msg_s0, msg_s1;
    loop_ctrl_strides(cur, n, T, cur_s0, cur_s1);
    loop_ctrl_strides(msg, n, T, msg_s0, msg_s1);

    cudaStream_t stream = ctx.stream();

    {
        const int block_size = 256;
        const ggml_cuda_kernel_launch_params params(dim3(rank, T, 1), dim3(block_size, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_down_f32<block_size>, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) w_down->data, (float *) gate->data, (int) n,
                cur_s0, cur_s1, msg_s0, msg_s1, (int64_t) (w_down->nb[1]/sizeof(float)), (int64_t) (gate->nb[1]/sizeof(float)), eps);
    }
    {
        const int rows_per_block = 8;
        const ggml_cuda_kernel_launch_params params(dim3((n + rows_per_block - 1)/rows_per_block, T, 1), dim3(WARP_SIZE, rows_per_block, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_up_f32, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                (const float *) w_gain->data, (const float *) w_forget->data, (float *) dst->data, (int) n, (int) rank,
                cur_s0, cur_s1, msg_s0, msg_s1, (int64_t) (gate->nb[1]/sizeof(float)),
                (int64_t) (w_gain->nb[1]/sizeof(float)), (int64_t) (w_forget->nb[1]/sizeof(float)), (int64_t) (dst->nb[1]/sizeof(float)));
    }
}

// the down products of a group of loop controllers: one block per RPB down-weight rows and controller; the weight rows are loaded before the PDL wait
// cur and msg are staged in shared memory with consecutive channels in consecutive lanes
#define LOOP_CTRL_GROUP_THREADS 256
#define LOOP_CTRL_GROUP_MAX_N4  4   // float4 of each half of a weight row per thread: n <= 4*4*256
#define LOOP_CTRL_GROUP_MAX_R   4   // rank values per lane in the up kernel: rank <= 4*32
#define LOOP_CTRL_GROUP_ROWS    (LOOP_CTRL_GROUP_THREADS/WARP_SIZE)  // channels per block sum of the up kernel
#define LOOP_CTRL_GROUP_CPW     2   // channels per warp in the up kernel (CPW block sums per block)

static_assert(2*LOOP_CTRL_GROUP_MAX_N4*4*LOOP_CTRL_GROUP_THREADS*sizeof(float) + 2*LOOP_CTRL_GROUP_ROWS*sizeof(float4) <= 48*1024,
        "the down kernel's shared memory fits the default limit");

// one float from global to shared memory without waiting (cp.async where available)
static __device__ __forceinline__ void loop_ctrl_stage_one(float * dst, const float * src) {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(ggml_cuda_cvta_generic_to_shared(dst)), "l"(src));
#else
    *dst = *src;
#endif // CP_ASYNC_AVAILABLE
}

template <int RPB>
static __global__ void __launch_bounds__(LOOP_CTRL_GROUP_THREADS) loop_ctrl_group_down_f32(
        const ggml_cuda_loop_ctrl_group grp, float * gate, unsigned int * counter) {
    ggml_cuda_pdl_lc();
    const int c    = blockIdx.y;
    const int r0   = blockIdx.x*RPB;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int n    = grp.n;
    const int n4   = n/4;

    const ggml_cuda_loop_ctrl_unit & u = grp.u[c];

    float4 wc[RPB][LOOP_CTRL_GROUP_MAX_N4];
    float4 wm[RPB][LOOP_CTRL_GROUP_MAX_N4];
#pragma unroll
    for (int j = 0; j < RPB; ++j) {
        const float4 * w4 = (const float4 *) (u.wd + (int64_t) (r0 + j)*2*n);
#pragma unroll
        for (int m = 0; m < LOOP_CTRL_GROUP_MAX_N4; ++m) {
            const int i4 = tid + m*LOOP_CTRL_GROUP_THREADS;
            wc[j][m] = i4 < n4 ? w4[i4]      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            wm[j][m] = i4 < n4 ? w4[n4 + i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    ggml_cuda_pdl_sync();

    // the up kernel counts its finished blocks here (one counter per controller); it starts after this kernel is done
    if (blockIdx.x == 0 && c == 0 && tid < GGML_CUDA_LOOP_CTRL_GROUP_MAX) {
        counter[tid] = 0;
    }

    // cur at lcg_x[0], msg at lcg_x[n]
    extern __shared__ float lcg_x[];
    for (int i = tid; i < n; i += LOOP_CTRL_GROUP_THREADS) {
        loop_ctrl_stage_one(lcg_x + i,     u.cur + i*u.cur_s);
        loop_ctrl_stage_one(lcg_x + n + i, u.msg + i*u.msg_s);
    }
#ifdef CP_ASYNC_AVAILABLE
    cp_async_wait_all();
#endif // CP_ASYNC_AVAILABLE
    __syncthreads();

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd[RPB];
#pragma unroll
    for (int j = 0; j < RPB; ++j) {
        dd[j] = make_float2(0.0f, 0.0f);
    }
#pragma unroll
    for (int m = 0; m < LOOP_CTRL_GROUP_MAX_N4; ++m) {
        const int i4 = tid + m*LOOP_CTRL_GROUP_THREADS;
        if (i4 < n4) {
            const float4 c4 = ((const float4 *) lcg_x)[i4];
            const float4 m4 = ((const float4 *) (lcg_x + n))[i4];
            const float  cv[4] = { c4.x, c4.y, c4.z, c4.w };
            const float  mv[4] = { m4.x, m4.y, m4.z, m4.w };
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                ss.x += cv[q]*cv[q];
                ss.y += mv[q]*mv[q];
            }
#pragma unroll
            for (int j = 0; j < RPB; ++j) {
                const float wcv[4] = { wc[j][m].x, wc[j][m].y, wc[j][m].z, wc[j][m].w };
                const float wmv[4] = { wm[j][m].x, wm[j][m].y, wm[j][m].z, wm[j][m].w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    dd[j].x += wcv[q]*cv[q];
                    dd[j].y += wmv[q]*mv[q];
                }
            }
        }
    }

    // block_reduce's two levels (each component on its own) for every row at once; warp 0 finishes
    __shared__ float4 s_red[RPB][LOOP_CTRL_GROUP_ROWS];
    const float sx = warp_reduce_sum(ss.x);
    const float sy = warp_reduce_sum(ss.y);
#pragma unroll
    for (int j = 0; j < RPB; ++j) {
        const float4 v = make_float4(sx, sy, warp_reduce_sum(dd[j].x), warp_reduce_sum(dd[j].y));
        if (lane == 0) {
            s_red[j][warp] = v;
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int j = 0; j < RPB; ++j) {
            float4 v = lane < LOOP_CTRL_GROUP_ROWS ? s_red[j][lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            v.x = warp_reduce_sum(v.x);
            v.y = warp_reduce_sum(v.y);
            v.z = warp_reduce_sum(v.z);
            v.w = warp_reduce_sum(v.w);
            if (lane == 0) {
                gate[(int64_t) c*grp.rank + r0 + j] = rsqrtf(v.x/n + u.eps)*v.z + rsqrtf(v.y/n + u.eps)*v.w;
            }
        }
    }
}

// the up products: each warp takes CPW channels of a controller, tmp = cur - tanh(wf . gate)*cur + tanh(wg . gate)*msg, and the sums of squares of ROWS channels (partial blockIdx.x*CPW + h)
// the last block of each controller adds its sums in order, normalizes and writes the outputs; with shared_tail the grid's last block does it for every controller, so an output may overlap any input
static __global__ void __launch_bounds__(LOOP_CTRL_GROUP_THREADS, 4) loop_ctrl_group_up_f32(
        const ggml_cuda_loop_ctrl_group grp, const float * gate, float * tmp, float * partial, unsigned int * counter,
        const int nblk) {
    ggml_cuda_pdl_lc();
    const int c    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int row  = tid / WARP_SIZE;
    const int n    = grp.n;
    const int rank = grp.rank;

    const ggml_cuda_loop_ctrl_unit & u = grp.u[c];

    const int i0 = blockIdx.x*LOOP_CTRL_GROUP_CPW*LOOP_CTRL_GROUP_ROWS + row;  // channel h: i0 + h*ROWS
    float wg[LOOP_CTRL_GROUP_CPW][LOOP_CTRL_GROUP_MAX_R];
    float wf[LOOP_CTRL_GROUP_CPW][LOOP_CTRL_GROUP_MAX_R];
#pragma unroll
    for (int h = 0; h < LOOP_CTRL_GROUP_CPW; ++h) {
        const int i = i0 + h*LOOP_CTRL_GROUP_ROWS;
#pragma unroll
        for (int m = 0; m < LOOP_CTRL_GROUP_MAX_R; ++m) {
            const int k = lane + m*WARP_SIZE;
            wg[h][m] = i < n && k < rank ? u.wg[(int64_t) i*rank + k] : 0.0f;
            wf[h][m] = i < n && k < rank ? u.wf[(int64_t) i*rank + k] : 0.0f;
        }
    }

    ggml_cuda_pdl_sync();

    float g[LOOP_CTRL_GROUP_CPW];
    float f[LOOP_CTRL_GROUP_CPW];
#pragma unroll
    for (int h = 0; h < LOOP_CTRL_GROUP_CPW; ++h) {
        g[h] = 0.0f;
        f[h] = 0.0f;
    }
#pragma unroll
    for (int m = 0; m < LOOP_CTRL_GROUP_MAX_R; ++m) {
        const int k = lane + m*WARP_SIZE;
        if (k < rank) {
            const float x = gate[(int64_t) c*rank + k];
#pragma unroll
            for (int h = 0; h < LOOP_CTRL_GROUP_CPW; ++h) {
                g[h] += wg[h][m]*x;
                f[h] += wf[h][m]*x;
            }
        }
    }
#pragma unroll
    for (int h = 0; h < LOOP_CTRL_GROUP_CPW; ++h) {
        g[h] = warp_reduce_sum(g[h]);
        f[h] = warp_reduce_sum(f[h]);
    }

    // the butterfly reduction leaves every sum in every lane: lane h combines channel h
    static_assert(LOOP_CTRL_GROUP_CPW <= WARP_SIZE, "a lane per channel");
    __shared__ float s_sq[LOOP_CTRL_GROUP_CPW][LOOP_CTRL_GROUP_ROWS];
    __shared__ bool  s_last;
    if (lane < LOOP_CTRL_GROUP_CPW) {
        const int h = lane;
        float gt = 0.0f;
        float ft = 0.0f;
#pragma unroll
        for (int hh = 0; hh < LOOP_CTRL_GROUP_CPW; ++hh) {
            if (hh == h) {
                gt = g[hh];
                ft = f[hh];
            }
        }
        const int i = i0 + h*LOOP_CTRL_GROUP_ROWS;
        float d = 0.0f;
        if (i < n) {
            const float cv = u.cur[(int64_t) i*u.cur_s];
            const float mv = u.msg[(int64_t) i*u.msg_s];
            const float a  = __fsub_rn(cv, __fmul_rn(tanhf(ft), cv));
            d = __fadd_rn(a, __fmul_rn(tanhf(gt), mv));
            tmp[(int64_t) c*n + i] = d;
        }
        s_sq[h][row] = d*d;
    }
    __syncthreads();
    if (tid < LOOP_CTRL_GROUP_CPW) {
        const int h = tid;
        const int p = blockIdx.x*LOOP_CTRL_GROUP_CPW + h;
        if (p < nblk) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < LOOP_CTRL_GROUP_ROWS; ++k) {
                s += s_sq[h][k];
            }
            partial[(int64_t) c*nblk + p] = s;
        }
    }
    // the barrier orders every thread's stores of tmp and partial before thread 0's fence and count, as in a grid sync
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const unsigned int total = grp.shared_tail ? gridDim.x*gridDim.y : gridDim.x;
        s_last = atomicAdd(counter + (grp.shared_tail ? 0 : c), 1u) == total - 1;
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    __threadfence();

    // other blocks' stores are read with volatile loads; per controller, the block sums in order, then the outputs
    const volatile float * vpart = partial;
    const volatile float * vtmp  = tmp;
    __shared__ float s_red[LOOP_CTRL_GROUP_ROWS];
    const int c0 = grp.shared_tail ? 0           : c;
    const int c1 = grp.shared_tail ? grp.n_units : c + 1;
    for (int cc = c0; cc < c1; ++cc) {
        const ggml_cuda_loop_ctrl_unit & v = grp.u[cc];
        float s = 0.0f;
        for (int b = tid; b < nblk; b += LOOP_CTRL_GROUP_THREADS) {
            s += vpart[(int64_t) cc*nblk + b];
        }
        s = warp_reduce_sum(s);
        if (lane == 0) {
            s_red[row] = s;
        }
        __syncthreads();

        constexpr int PER = LOOP_CTRL_GROUP_MAX_N4*4;  // n <= PER*LOOP_CTRL_GROUP_THREADS values per thread
        float w[PER];
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int k = tid + j*LOOP_CTRL_GROUP_THREADS;
            w[j] = k < n && v.nw ? v.nw[k] : 1.0f;
        }
        const float x     = warp_reduce_sum(lane < LOOP_CTRL_GROUP_ROWS ? s_red[lane] : 0.0f);
        const float scale = v.nw ? rsqrtf(x/n + v.neps) : 1.0f;
        float d[PER];
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int k = tid + j*LOOP_CTRL_GROUP_THREADS;
            d[j] = k < n ? vtmp[(int64_t) cc*n + k] : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int k = tid + j*LOOP_CTRL_GROUP_THREADS;
            if (k < n) {
                v.out[k] = v.nw ? __fmul_rn(__fmul_rn(scale, d[j]), w[j]) : d[j];
            }
        }
        // s_red is written again by the next controller
        __syncthreads();
    }
}

bool ggml_cuda_loop_ctrl_group_supported(int n, int rank) {
    return n > 0 && n % 4 == 0 && n/4 <= LOOP_CTRL_GROUP_MAX_N4*LOOP_CTRL_GROUP_THREADS && rank > 0 &&
        rank <= LOOP_CTRL_GROUP_MAX_R*WARP_SIZE;
}

template <int RPB>
static void loop_ctrl_group_launch(const ggml_cuda_loop_ctrl_group & grp, float * gate, float * tmp, float * partial,
        unsigned int * counter, const int nblk, cudaStream_t stream) {
    {
        const ggml_cuda_kernel_launch_params params(dim3((unsigned) (grp.rank/RPB), (unsigned) grp.n_units, 1u),
                dim3(LOOP_CTRL_GROUP_THREADS, 1, 1), 2*grp.n*sizeof(float), stream);
        ggml_cuda_kernel_launch(loop_ctrl_group_down_f32<RPB>, params, grp, gate, counter);
    }
    {
        const int nup = (nblk + LOOP_CTRL_GROUP_CPW - 1)/LOOP_CTRL_GROUP_CPW;
        const ggml_cuda_kernel_launch_params params(dim3((unsigned) nup, (unsigned) grp.n_units, 1u),
                dim3(LOOP_CTRL_GROUP_THREADS, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(loop_ctrl_group_up_f32, params, grp, (const float *) gate, tmp, partial, counter, nblk);
    }
}

void ggml_cuda_op_loop_ctrl_group(ggml_backend_cuda_context & ctx, const ggml_cuda_loop_ctrl_group & grp) {
    GGML_ASSERT(grp.n_units >= 1 && grp.n_units <= GGML_CUDA_LOOP_CTRL_GROUP_MAX &&
        ggml_cuda_loop_ctrl_group_supported(grp.n, grp.rank));
    for (int c = 0; c < grp.n_units; ++c) {
        GGML_ASSERT(((uintptr_t) grp.u[c].wd) % 16 == 0 && grp.u[c].out != nullptr);
    }

    cudaStream_t stream = ctx.stream();
    const int nblk = (grp.n + LOOP_CTRL_GROUP_ROWS - 1)/LOOP_CTRL_GROUP_ROWS;

    // gate [n_units, rank], tmp [n_units, n], the block sums [n_units, nblk] and the block counters
    const size_t n_f = (size_t) grp.n_units*(grp.rank + grp.n + nblk) + GGML_CUDA_LOOP_CTRL_GROUP_MAX;
    ggml_cuda_pool_alloc<float> buf(ctx.pool(), n_f);
    float        * gate    = buf.get();
    float        * tmp     = gate + (size_t) grp.n_units*grp.rank;
    float        * partial = tmp + (size_t) grp.n_units*grp.n;
    unsigned int * counter = (unsigned int *) (partial + (size_t) grp.n_units*nblk);

    // two rows per block with more than one controller (enough blocks for the SMs): every block reads all of cur and msg, so this halves those reads
    if (grp.n_units > 1 && grp.rank % 2 == 0) {
        loop_ctrl_group_launch<2>(grp, gate, tmp, partial, counter, nblk, stream);
    } else {
        loop_ctrl_group_launch<1>(grp, gate, tmp, partial, counter, nblk, stream);
    }
}

// one thread per bias row j, keeping its K <= GGML_CUDA_REL_BIAS_MAX_K weights in registers; a block takes the columns in tiles of REL_BIAS_COLS
// the dot product is full FP32 in k order, while the unfused MUL_MAT may use TF32 in cuBLAS, so the result is not bit-identical
static constexpr int REL_BIAS_COLS = 8;

static __global__ void rel_bias_f32(const float * w, const float * r, const float * s, float * dst,
        const int K, const int nrows_w, const int nrows, const int64_t ncols) {
    __shared__ float r_tile[REL_BIAS_COLS][GGML_CUDA_REL_BIAS_MAX_K];
    __shared__ float s_tile[REL_BIAS_COLS];

    ggml_cuda_pdl_lc();
    const int j = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    float wj[GGML_CUDA_REL_BIAS_MAX_K];
#pragma unroll
    for (int k = 0; k < GGML_CUDA_REL_BIAS_MAX_K; ++k) {
        wj[k] = k < K && j < nrows_w ? w[(int64_t) j*K + k] : 0.0f;
    }

    for (int64_t c0 = (int64_t) blockIdx.y*REL_BIAS_COLS; c0 < ncols; c0 += (int64_t) gridDim.y*REL_BIAS_COLS) {
        const int nc = (int) min((int64_t) REL_BIAS_COLS, ncols - c0);

        __syncthreads();
        for (int t = threadIdx.x; t < nc*K; t += blockDim.x) {
            r_tile[t/K][t%K] = r[c0*K + t];
        }
        for (int t = threadIdx.x; t < nc; t += blockDim.x) {
            s_tile[t] = s[c0 + t];
        }
        __syncthreads();

        if (j >= nrows) {
            continue;
        }
        for (int c = 0; c < nc; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < GGML_CUDA_REL_BIAS_MAX_K; ++k) {
                if (k < K) {
                    acc += wj[k]*r_tile[c][k];
                }
            }
            dst[(c0 + c)*nrows + j] = acc - s_tile[c];
        }
    }
}

void ggml_cuda_op_rel_bias(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * r, const ggml_tensor * s,
        ggml_tensor * dst) {
    GGML_ASSERT(w->type == GGML_TYPE_F32 && r->type == GGML_TYPE_F32 && s->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(w) && ggml_is_contiguous(r) && ggml_is_contiguous(s) && ggml_is_contiguous(dst));

    const int     K     = (int) w->ne[0];
    const int     nrows = (int) dst->ne[0];
    const int64_t ncols = ggml_nrows(dst);
    GGML_ASSERT(K <= GGML_CUDA_REL_BIAS_MAX_K && r->ne[0] == K && w->ne[1] <= nrows && ggml_nelements(s) == ncols);

    const int  block_size = 64;
    // grid.y at most the SM count, so with more column tiles than SMs a block reuses the weights in its registers across tiles
    const int  nsm        = ggml_cuda_info().devices[ctx.device].nsm;
    const dim3 grid((nrows + block_size - 1)/block_size, (unsigned) std::min<int64_t>((ncols + REL_BIAS_COLS - 1)/REL_BIAS_COLS, nsm), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(rel_bias_f32, params,
            (const float *) w->data, (const float *) r->data, (const float *) s->data, (float *) dst->data, K, (int) w->ne[1], nrows, ncols);
}

// the same with the sink logits folded in (decode and verify steps): block (bx, col) sums s = sw[:, h] . x[:, t] for column col = h + t*n_head (n_embd <= 16*REL_BIAS_SINK_THREADS, weights before the PDL wait)
// then thread j of its rows stores w[:, j] . r[:, col] - s, summed in rel_bias_f32's k order
static constexpr int REL_BIAS_SINK_THREADS = 256;

template <typename TS>
static __device__ __forceinline__ void rel_bias_load8(const TS * p, float (&v)[8]) {
    if constexpr (std::is_same_v<TS, float>) {
        const float4 a = ((const float4 *) p)[0];
        const float4 b = ((const float4 *) p)[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        const uint4 u = *(const uint4 *) p;
        TS h[8];
        memcpy(h, &u, sizeof(u));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = ggml_cuda_cast<float>(h[i]);
        }
    }
}

template <typename TS>
static __global__ void __launch_bounds__(REL_BIAS_SINK_THREADS) rel_bias_sink_f32(
        const float * w, const float * r, float * dst, const int K, const int nrows_w, const int nrows,
        const TS * sw, const float * x, const int n_embd, const int n_head, const int64_t sw_s1, const int64_t x_s1) {
    __shared__ float s_part[REL_BIAS_SINK_THREADS/WARP_SIZE];

    const unsigned int col = blockIdx.y;
    const int h  = col % n_head;
    const int tk = col / n_head;
    const int j  = blockIdx.x*blockDim.x + threadIdx.x;
    const int n8 = n_embd/8;

    ggml_cuda_pdl_lc();
    // the weights: the sink row of head h (at most two chunks of 8 per thread) and bias row j
    float sv[2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int k8 = threadIdx.x + i*REL_BIAS_SINK_THREADS;
        if (k8 < n8) {
            rel_bias_load8(sw + (int64_t) h*sw_s1 + k8*8, sv[i]);
        }
    }
    float wj[GGML_CUDA_REL_BIAS_MAX_K];
#pragma unroll
    for (int k = 0; k < GGML_CUDA_REL_BIAS_MAX_K; ++k) {
        wj[k] = k < K && j < nrows_w ? w[(int64_t) j*K + k] : 0.0f;
    }

    ggml_cuda_pdl_sync();
    float rc[GGML_CUDA_REL_BIAS_MAX_K];
#pragma unroll
    for (int k = 0; k < GGML_CUDA_REL_BIAS_MAX_K; ++k) {
        rc[k] = k < K ? r[(int64_t) col*K + k] : 0.0f;
    }
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int k8 = threadIdx.x + i*REL_BIAS_SINK_THREADS;
        if (k8 < n8) {
            float xv[8];
            rel_bias_load8(x + (int64_t) tk*x_s1 + k8*8, xv);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                acc += sv[i][q]*xv[q];
            }
        }
    }
    acc = warp_reduce_sum(acc);
    if (threadIdx.x % WARP_SIZE == 0) {
        s_part[threadIdx.x / WARP_SIZE] = acc;
    }
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < REL_BIAS_SINK_THREADS/WARP_SIZE; ++k) {
        s += s_part[k];
    }

    if (j >= nrows) {
        return;
    }
    float b = 0.0f;
#pragma unroll
    for (int k = 0; k < GGML_CUDA_REL_BIAS_MAX_K; ++k) {
        if (k < K) {
            b += wj[k]*rc[k];
        }
    }
    dst[(int64_t) col*nrows + j] = b - s;
}

bool ggml_cuda_rel_bias_sink_supported(const ggml_tensor * sw, const ggml_tensor * x, const ggml_tensor * dst) {
    const size_t ts = ggml_type_size(sw->type);
    return (sw->type == GGML_TYPE_F32 || sw->type == GGML_TYPE_F16 || sw->type == GGML_TYPE_BF16) && x->type == GGML_TYPE_F32 &&
        sw->nb[0] == ts && x->nb[0] == sizeof(float) && sw->ne[0] % 8 == 0 && sw->ne[0] <= 16*REL_BIAS_SINK_THREADS &&
        // 16-byte loads of 8 values
        (uintptr_t) sw->data % 16 == 0 && sw->nb[1] % 16 == 0 && (uintptr_t) x->data % 16 == 0 && x->nb[1] % 16 == 0 &&
        // one block row per column, each summing its own sink logit; a long prompt keeps the matvec, which reads x once per row block
        x->ne[1]*x->ne[2] <= GGML_CUDA_REL_BIAS_SINK_MAX_T && dst->ne[0] <= INT32_MAX - REL_BIAS_SINK_THREADS;
}

void ggml_cuda_op_rel_bias_sink(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * r, const ggml_tensor * sw,
        const ggml_tensor * x, ggml_tensor * dst) {
    GGML_ASSERT(w->type == GGML_TYPE_F32 && r->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(w) && ggml_is_contiguous(r) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_cuda_rel_bias_sink_supported(sw, x, dst));

    const int     K      = (int) w->ne[0];
    const int     nrows  = (int) dst->ne[0];
    const int64_t ncols  = ggml_nrows(dst);
    const int     n_head = (int) sw->ne[1];
    const int     n_embd = (int) sw->ne[0];
    GGML_ASSERT(K <= GGML_CUDA_REL_BIAS_MAX_K && r->ne[0] == K && w->ne[1] <= nrows && x->ne[0] == n_embd &&
        dst->ne[1] == n_head && ncols == (int64_t) n_head*x->ne[1]);

    const dim3 grid((nrows + REL_BIAS_SINK_THREADS - 1)/REL_BIAS_SINK_THREADS, (unsigned) ncols, 1);
    const ggml_cuda_kernel_launch_params params(grid, dim3(REL_BIAS_SINK_THREADS, 1, 1), 0, ctx.stream());

    const int64_t sw_s1 = sw->nb[1]/ggml_type_size(sw->type);
    const int64_t x_s1  = x->nb[1]/sizeof(float);
    auto launch = [&](auto kernel, const auto * sw_d) {
        ggml_cuda_kernel_launch(kernel, params, (const float *) w->data, (const float *) r->data, (float *) dst->data, K,
            (int) w->ne[1], nrows, sw_d, (const float *) x->data, n_embd, n_head, sw_s1, x_s1);
    };
    switch (sw->type) {
        case GGML_TYPE_F32:  launch(rel_bias_sink_f32<float>,       (const float *)       sw->data); break;
        case GGML_TYPE_F16:  launch(rel_bias_sink_f32<half>,        (const half *)        sw->data); break;
        case GGML_TYPE_BF16: launch(rel_bias_sink_f32<nv_bfloat16>, (const nv_bfloat16 *) sw->data); break;
        default: GGML_ABORT("rel_bias: unsupported sink weight type %s", ggml_type_name(sw->type));
    }
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

static constexpr ggml_op ggml_cuda_situ_ops[] = {
    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
};

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
// matched without launching, so that the gate_up matmul can do it as its epilogue
bool ggml_cuda_match_situ(const ggml_cgraph * cgraph, int i, ggml_cuda_situ_match & sm) {
    const ggml_op * ops = ggml_cuda_situ_ops;
    constexpr int   n   = GGML_CUDA_SITU_NODES;

    if (i + n > cgraph->n_nodes) {
        return false;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return false;
        }
    }

    ggml_tensor * const * nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return false;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return false;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    sm.gate = gate;
    sm.up   = up;
    sm.out  = nd[9];
    const int sk[4] = { 0, 2, 6, 8 };
    for (int k = 0; k < 4; ++k) {
        sm.s[k] = ggml_get_op_params_f32(nd[sk[k]], 0);
        sm.b[k] = ggml_get_op_params_f32(nd[sk[k]], 1);
    }
    return true;
}

static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op * ops = ggml_cuda_situ_ops;
    constexpr int   n   = GGML_CUDA_SITU_NODES;

    ggml_cuda_situ_match sm;
    if (!ggml_cuda_match_situ(cgraph, i, sm)) {
        return 0;
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    ggml_cuda_op_situ(*cuda_ctx, sm.gate, sm.up, sm.s, sm.b, sm.out);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
int ggml_cuda_match_depth_mix(const ggml_cgraph * cgraph, int i, ggml_cuda_depth_mix_match & match) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1)) {
        return 0;
    }

    match.stack    = stack;
    match.cur      = cur;
    match.query    = query;
    match.dst      = mm2;
    match.norm_cur = has_norm;
    match.eps      = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    match.scale    = ggml_get_op_params_f32(sm, 0);
    return n;
}

static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_cuda_depth_mix_match match;
    const int n = ggml_cuda_match_depth_mix(cgraph, i, match);
    if (n == 0) {
        return 0;
    }

    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = match.norm_cur;
    const ggml_tensor * stack    = match.stack;
    const ggml_tensor * cur      = match.cur;
    const ggml_tensor * query    = match.query;
    ggml_tensor *       mm2      = match.dst;
    const ggml_tensor * sm       = cgraph->nodes[i + n - 4];
    const int64_t       ne       = cur->ne[0];
    const int64_t       T        = cur->ne[2];
    const int64_t       Q        = query->ne[1];
    const int           j        = i + (has_norm ? 1 : 0);
    const bool          has_rep  = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n_ops = 0;
    if (has_norm) {
        ops[n_ops++] = GGML_OP_RMS_NORM;
    }
    ops[n_ops++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n_ops++] = GGML_OP_REPEAT;
    }
    ops[n_ops++] = GGML_OP_MUL_MAT;
    ops[n_ops++] = GGML_OP_SOFT_MAX;
    ops[n_ops++] = GGML_OP_TRANSPOSE;
    ops[n_ops++] = GGML_OP_CONT;
    ops[n_ops++] = GGML_OP_MUL_MAT;
    GGML_ASSERT(n_ops == n);

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;

    // the rms_norm * weight after a one-query mix: [VIEW -> CONT ->] RESHAPE -> RMS_NORM -> MUL(weight) (a SWA layer's attention input has the view and cont, the FFN input only the reshape)
    if (Q == 1) {
        for (const bool has_view : { false, true }) {
            ggml_op ext[16];
            int     m = 0;
            for (int k = 0; k < n; ++k) {
                ext[m++] = ops[k];
            }
            if (has_view) {
                ext[m++] = GGML_OP_VIEW;
                ext[m++] = GGML_OP_CONT;
            }
            ext[m++] = GGML_OP_RESHAPE;
            ext[m++] = GGML_OP_RMS_NORM;
            ext[m++] = GGML_OP_MUL;
            if (i + m > cgraph->n_nodes) {
                continue;
            }
            bool match = true;
            for (int k = n; k < m; ++k) {
                if (cgraph->nodes[i + k]->op != ext[k]) {
                    match = false;
                    break;
                }
            }
            if (!match) {
                continue;
            }
            const ggml_tensor * vw  = has_view ? cgraph->nodes[i + n]     : nullptr;
            const ggml_tensor * cp  = has_view ? cgraph->nodes[i + n + 1] : nullptr;
            const ggml_tensor * rs  = cgraph->nodes[i + m - 3];
            const ggml_tensor * rn  = cgraph->nodes[i + m - 2];
            ggml_tensor *       mul = cgraph->nodes[i + m - 1];
            const ggml_tensor * w   = mul->src[0] == rn ? mul->src[1] : mul->src[0];
            if ((has_view && (vw->src[0] != mm2 || vw->view_offs != 0 || !ggml_is_contiguous(vw) || cp->src[0] != vw ||
                              ggml_nelements(vw) != ggml_nelements(mm2))) ||
                rs->src[0] != (has_view ? cp : mm2) || rn->src[0] != rs || (mul->src[0] != rn && mul->src[1] != rn) ||
                rn->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || rs->ne[0] != ne || ggml_nrows(rs) != T ||
                !ggml_are_same_shape(mul, rn) ||
                !ggml_cuda_depth_mix_norm_supported(stack, cur, query, w, mul)) {
                continue;
            }
            const int out_n = i + m - 1;
            if (!ggml_can_fuse_subgraph(cgraph, i, m, ext, &out_n, 1) ||
                !ggml_cuda_check_fusion_memory_ranges(cgraph, i, m, &out_n, 1)) {
                continue;
            }
            ggml_cuda_op_depth_mix_norm(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), w,
                    ggml_get_op_params_f32(rn, 0), mul);
            return m - 1;
        }
    }

    const int out = i + n - 1;
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, match.eps, query, match.scale, mm2);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD, optionally after the copies of msg, or of cur and msg, from columns of [k, n, T] tensors
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    // the nodes before the CONCAT: none, CONT -> RESHAPE -> RESHAPE for msg, or the same for cur, VIEW and the same for msg
    int n_pre = 0;
    if (cgraph->nodes[i]->op == GGML_OP_CONT) {
        if (i + 3 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_CONCAT) {
            n_pre = 3;
        } else if (i + 7 < cgraph->n_nodes && cgraph->nodes[i + 7]->op == GGML_OP_CONCAT) {
            n_pre = 7;
        } else {
            return 0;
        }
    }
    const int ic = i + n_pre;

    if (ic + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[ic + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + ic;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // the subgraph without the VIEW of msg, which is a view of a tensor outside of it
    int     idxs[7 + n];
    ggml_op sub_ops[7 + n];
    int     count = 0;

    // the tensors the kernels read cur and msg from
    const ggml_tensor * cur_src = cur;
    const ggml_tensor * msg_src = msg;
    if (n_pre > 0) {
        ggml_tensor ** pre = cgraph->nodes + i;

        // pre[k] copies a [1, n, T] tensor to x, pre[k + 2] is x as the CONCAT input x3
        auto is_copy = [&](int k, const ggml_tensor * x, const ggml_tensor * x3) {
            const ggml_tensor * v = pre[k]->src[0];
            return pre[k]->op == GGML_OP_CONT && pre[k + 1] == x && x->op == GGML_OP_RESHAPE && x->src[0] == pre[k] && pre[k + 2] == x3 &&
                v->ne[0] == 1 && v->ne[1] == ne && v->ne[2] == T &&
                v->nb[1] % sizeof(float) == 0 && v->nb[2] % sizeof(float) == 0;
        };
        // the kernels read cur as it is, so it must be neither msg nor the copy of msg, which is skipped
        if (!is_copy(n_pre - 3, msg, cc->src[1]) || cur == msg || cur == pre[n_pre - 3]) {
            return 0;
        }
        msg_src = pre[n_pre - 3]->src[0];
        if (n_pre == 7) {
            if (!is_copy(0, cur, cc->src[0]) || pre[3] != msg_src || msg_src->op != GGML_OP_VIEW) {
                return 0;
            }
            cur_src = pre[0]->src[0];
        }
        for (int k = 0; k < n_pre; ++k) {
            if (pre[k]->op != GGML_OP_VIEW) {
                idxs[count]    = i + k;
                sub_ops[count] = pre[k]->op;
                count++;
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        idxs[count]    = ic + k;
        sub_ops[count] = ops[k];
        count++;
    }

    // dst may be cur where the kernels read cur directly: both kernels read each element of cur before it is overwritten
    const bool in_place = cur_src == cur && dst->data == cur->data;

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    // only dst may be cur, so down is checked without may_alias
    const int outs[] = { ic + 3, ic + n - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, sub_ops, outs, 2) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[0], 1) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[1], 1, in_place ? cur : nullptr) || ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }
    // the range check above skips the msg VIEW in the subgraph and sources without an op, so check down and dst against the columns
    for (const ggml_tensor * out : std::initializer_list<const ggml_tensor *>{ down, dst }) {
        if ((n_pre > 0 && ggml_cuda_tensors_overlap(out, msg_src)) || (n_pre == 7 && ggml_cuda_tensors_overlap(out, cur_src))) {
            return 0;
        }
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur_src, msg_src, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n_pre + n - 1;
}

// the nodes of a short conv subgraph: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
// matched without launching, so that a producer of cur can do the conv as its epilogue
bool ggml_cuda_match_short_conv(const ggml_cgraph * cgraph, int i, ggml_cuda_short_conv_match & mt) {

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return false;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return false;
    }

    int *     idxs  = mt.idxs;
    ggml_op * ops   = mt.ops;
    int &     n_sub = mt.n_sub;
    n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return false;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return false;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return false;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return false;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return false;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return false;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return false;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return false;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return false;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return false;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return false;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return false;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return false;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    // one thread runs the whole sequence of a channel, so it reads all its inputs before it writes any output
    const bool one_run      = cur_in_place || Ts <= 8;
    // with the recurrent states read in place from the cache, past is the cell itself: a thread reads the K - 1 past
    // values of its channel into registers before it stores the new ones at the same addresses, so the exact alias is
    // safe when one thread has the whole sequence
    const bool past_is_cell = one_run && kw == 1 && past->data == cell->data &&
        past->nb[1] == (size_t) ch_s*sizeof(float) && past->nb[2] == (size_t) seq_s*sizeof(float);
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return false;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return false;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return false;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = one_run ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    mt.args    = args;
    mt.cur     = cur;
    mt.n       = n;
    mt.cpy_idx = cpy_idx;
    return true;
}

static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_cuda_short_conv_match mt;
    if (!ggml_cuda_match_short_conv(cgraph, i, mt)) {
        return 0;
    }
    ggml_cuda_op_short_conv(*cuda_ctx, mt.args);
    return mt.n - 1;
}

// relative-position bias: PAD (zero rows after w) -> MUL_MAT(pad, r) -> SUB(one value per column)
static int ggml_cuda_try_fuse_rel_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };
    const int out = i + 2;
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1)) {
        return 0;
    }

    const ggml_tensor * pad = cgraph->nodes[i];
    const ggml_tensor * mm  = cgraph->nodes[i + 1];
    ggml_tensor *       dst = cgraph->nodes[i + 2];
    const ggml_tensor * w   = pad->src[0];
    const ggml_tensor * r   = mm->src[1];
    const ggml_tensor * s   = dst->src[1];

    // accept only zero rows after w (rp1 >= 0, every other value 0); op params: lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, circular
    for (int p = 0; p < 9; ++p) {
        const int32_t v = ggml_get_op_params_i32(pad, p);
        if (p == 3 ? v < 0 : v != 0) {
            return 0;
        }
    }
    // the chain must be pad -> mm -> dst with r and s from outside it, because the kernel never writes the PAD or MUL_MAT results
    if (mm->src[0] != pad || dst->src[0] != mm || r == pad || s == pad || s == mm ||
        ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || ggml_is_empty(dst)) {
        return 0;
    }
    if (w->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(r) || !ggml_is_contiguous(s) || !ggml_is_contiguous(dst) ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] > GGML_CUDA_REL_BIAS_MAX_K ||
        s->ne[0] != 1 || s->ne[1] != dst->ne[1] || s->ne[2] != dst->ne[2] || s->ne[3] != dst->ne[3]) {
        return 0;
    }
    // the kernel indexes the rows with int, rounded up to its 64-thread blocks
    if (dst->ne[0] > INT32_MAX - 64) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(w, dst) || ggml_cuda_tensors_overlap(r, dst) || ggml_cuda_tensors_overlap(s, dst)) {
        return 0;
    }

    ggml_cuda_op_rel_bias(*cuda_ctx, w, r, s, dst);
    return 2;
}

int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_CONT:
            return ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        case GGML_OP_PAD:
            return ggml_cuda_try_fuse_rel_bias(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}
