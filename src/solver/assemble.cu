// NVRTC. Each block reads one source's quadrature points in lockstep and
// writes consecutive target rows in column-major order. All arithmetic is
// double until the final store, including for a single-precision LU.
extern "C" __global__ void assemble(
    void *matrix, const double *panels, const unsigned char *rules,
    const double *points, const unsigned *spans, const double *images,
    unsigned n, unsigned copies, double k, double alpha_im, int single)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
    if (i >= n) return;
    unsigned idx = j*n + i;
    unsigned mask = rules[idx];
    if (mask == 255) return; // supplied by patch()
    const double *target = panels + 6*i, *ny = panels + 6*j + 3;
    double real = 0, imag = 0;
    for (unsigned image = 0; image < copies; ++image) {
        const double *sign = images + 3*image;
        double x = target[0]*sign[0], y = target[1]*sign[1], z = target[2]*sign[2];
        double nx = target[3]*sign[0], ny_t = target[4]*sign[1], nz = target[5]*sign[2];
        double nn = nx*ny[0] + ny_t*ny[1] + nz*ny[2];

        // A short rule can be disabled by kh even at a geometrically far pair.
        const unsigned *span = spans + 3*j;
        bool short_rule = (mask & (1u << image)) && span[1] != span[0];
        unsigned start = short_rule ? span[0] : span[1];
        unsigned end = short_rule ? span[1] : span[2];
        double kr = 0, ki = 0, wr = 0, wi = 0;
        for (unsigned p = start; p < end; ++p) {
            const double *q = points + 4ull*p;
            double dx = x-q[0], dy = y-q[1], dz = z-q[2];
            double r = sqrt(dx*dx + dy*dy + dz*dz), ir = 1.0/r, ir2 = ir*ir;
            double s, c;
            sincos(k*r, &s, &c);
            double scale = q[3] * 0.07957747154594767 * ir; // 1/(4 pi)
            double gr = c*scale, gi = -s*scale;
            double ry = dx*ny[0] + dy*ny[1] + dz*ny[2];
            double rx = dx*nx + dy*ny_t + dz*nz;
            kr += (gr*ir - gi*k) * (ry*ir);
            ki += (gi*ir + gr*k) * (ry*ir);
            double proj = rx*ry*ir2;
            double ar = ir2*nn - (3.0*ir2 - k*k)*proj;
            double ai = (k*ir)*nn - (3.0*k*ir)*proj;
            wr += gr*ar - gi*ai;
            wi += gi*ar + gr*ai;
        }
        real -= kr - alpha_im*wi;
        imag -= ki + alpha_im*wr;
    }
    if (single) ((float2*)matrix)[idx] = make_float2((float)real, (float)imag);
    else ((double2*)matrix)[idx] = make_double2(real, imag);
}

extern "C" __global__ void patch(
    void *matrix, const unsigned *indices, const double2 *values, unsigned count, int single)
{
    unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count) return;
    double2 v = values[p];
    if (single) ((float2*)matrix)[indices[p]] = make_float2((float)v.x, (float)v.y);
    else ((double2*)matrix)[indices[p]] = v;
}
