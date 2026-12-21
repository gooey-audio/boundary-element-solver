// Run the exact NVRTC kernel bodies serially for CPU-only regression tests.
// The Rust test supplies all buffers and compares every entry to assemble_matrices.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define __global__
struct { unsigned x, y; } blockIdx, threadIdx, blockDim;
struct double2 { double x, y; };
struct float2 { float x, y; };
double2 make_double2(double x, double y) { return {x, y}; }
float2 make_float2(float x, float y) { return {x, y}; }
#include "../../src/solver/assemble.cu"

template<class T> std::vector<T> read_array(unsigned n) {
    std::vector<T> v(n);
    if (fread(v.data(), sizeof(T), n, stdin) != n) std::abort();
    return v;
}

int main() {
    auto sizes = read_array<unsigned>(4);
    auto n = sizes[0], copies = sizes[1], count = sizes[2], points = sizes[3];
    auto params = read_array<double>(2);
    auto panels = read_array<double>(6*n);
    auto rules = read_array<unsigned char>(n*n);
    auto nodes = read_array<double>(4*points);
    auto spans = read_array<unsigned>(3*n);
    auto images = read_array<double>(3*copies);
    auto indices = read_array<unsigned>(count);
    auto values = read_array<double2>(count);
    std::vector<double2> a(n*n);
    std::vector<float2> b(n*n);
    blockDim.x = 1;
    for (int single : {0, 1}) {
        void *out = single ? (void*)b.data() : (void*)a.data();
        for (blockIdx.y = 0; blockIdx.y < n; ++blockIdx.y)
            for (blockIdx.x = 0; blockIdx.x < n; ++blockIdx.x)
                assemble(out, panels.data(), rules.data(), nodes.data(), spans.data(),
                         images.data(), n, copies, params[0], params[1], single);
        for (blockIdx.x = 0; blockIdx.x < count; ++blockIdx.x)
            patch(out, indices.data(), values.data(), count, single);
        fwrite(out, single ? sizeof(float2) : sizeof(double2), n*n, stdout);
    }
}
