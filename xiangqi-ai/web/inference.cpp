// Inference only. Arrays use HWC so the inner convolution loop can use WASM SIMD.
alignas(16) static float weights[600000];
alignas(16) static float encoded[90 * 42];
alignas(16) static float trunk[90 * 64], hidden[90 * 64], residual[90 * 64];
alignas(16) static float policy[90 * 50], spatial_value[90 * 8], flat_value[720], dense[128];
static unsigned char squares[90], frames[270];
static int moves[4500], offsets[100];

extern "C" {
float* weight_buffer() { return weights; }
float* policy_buffer() { return policy; }
unsigned char* board_buffer() { return squares; }
unsigned char* frame_buffer() { return frames; }
int* move_buffer() { return moves; }
int* offset_buffer() { return offsets; }
}

template<int In, int Out, int Kernel>
static const float* conv(const float* input, float* output, const float* params) {
    constexpr int padding = Kernel / 2;
    const float* bias = params + Kernel * Kernel * In * Out;
    for (int r = 0; r < 10; ++r) {
        for (int c = 0; c < 9; ++c) {
            float* pixel = output + (r * 9 + c) * Out;
            for (int o = 0; o < Out; ++o) pixel[o] = bias[o];
            for (int kr = 0; kr < Kernel; ++kr) {
                int rr = r + kr - padding;
                if (rr < 0 || rr >= 10) continue;
                for (int kc = 0; kc < Kernel; ++kc) {
                    int cc = c + kc - padding;
                    if (cc < 0 || cc >= 9) continue;
                    const float* x = input + (rr * 9 + cc) * In;
                    const float* w = params + (kr * Kernel + kc) * In * Out;
                    for (int i = 0; i < In; ++i) {
                        float v = x[i];
                        for (int o = 0; o < Out; ++o) pixel[o] += v * w[o];
                        w += Out;
                    }
                }
            }
        }
    }
    return bias + Out;
}

static float relu(float x) { return x > 0 ? x : 0; }

template<int In, int Out>
static const float* linear(const float* input, float* output, const float* params) {
    const float* bias = params + In * Out;
    for (int o = 0; o < Out; ++o) output[o] = bias[o];
    for (int i = 0; i < In; ++i) {
        const float* w = params + i * Out;
        for (int o = 0; o < Out; ++o) output[o] += input[i] * w[o];
    }
    return bias + Out;
}

extern "C" float predict() {
    for (int i = 0; i < 90 * 42; ++i) encoded[i] = 0;
    for (int frame = 0; frame < 3; ++frame) {
        for (int p = 0; p < 90; ++p) {
            int piece = frames[frame * 90 + p];
            if (piece) encoded[p * 42 + frame * 14 + piece - (piece < 8 ? 1 : 2)] = 1;
        }
    }
    const float* p = conv<42,64,3>(encoded, trunk, weights);
    for (float& x : trunk) x = relu(x);
    for (int layer = 0; layer < 6; ++layer) {
        p = conv<64,64,3>(trunk, hidden, p);
        for (float& x : hidden) x = relu(x);
        p = conv<64,64,3>(hidden, residual, p);
        for (int i = 0; i < 90 * 64; ++i) trunk[i] = relu(trunk[i] + residual[i]);
    }
    p = conv<64,50,1>(trunk, policy, p);
    p = conv<64,8,1>(trunk, spatial_value, p);
    for (int i = 0; i < 90; ++i) {
        for (int channel = 0; channel < 8; ++channel) {
            flat_value[channel * 90 + i] = relu(spatial_value[i * 8 + channel]);
        }
    }
    p = linear<720,128>(flat_value, dense, p);
    for (float& x : dense) x = relu(x);
    float value;
    linear<128,1>(dense, &value, p);
    return value;
}
