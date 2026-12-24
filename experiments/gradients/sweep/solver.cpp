// Optional CPU simulation of candidate ground-state preparation.
//
// The ctypes caller in train_born.py passes contiguous complex128 buffers.
// X has shape [n, d, d], C has shape [10, d, d] and the output states have
// shape [n, 10, d]. Every image has ten candidate Hamiltonians X[i] + C[k].
// Only the state vectors leave this function. The caller converts them to
// probabilities before the gradient calculation. Return the number of failures.

#include <algorithm>
#include <complex>
#include <vector>

#define MKL_Complex16 std::complex<double>
#if __has_include(<mkl/mkl.h>)
#include <mkl/mkl.h>
#else
#include <mkl.h>
#endif

using Complex = std::complex<double>;
constexpr int classes = 10;

extern "C" int prepare(int n, int d, const Complex* X, const Complex* C,
                       Complex* states, int threads) {
    int failed = 0;
    #pragma omp parallel num_threads(threads) reduction(+:failed)
    {
        // LAPACK overwrites its input. Reuse a private matrix and work arrays
        // per thread instead of allocating them for every candidate.
        std::vector<Complex> matrix(d*d), work(68*d), vectors(2*d);
        std::vector<double> energies(d), real_work(32*d);
        std::vector<int> int_work(16*d), support(2*d);

        #pragma omp for schedule(static)
        for (int m = 0; m < n * classes; ++m) {
            const auto image = X + (m / classes) * d*d;
            const auto label = C + (m % classes) * d*d;

            // Convert the lower triangle from NumPy row order to LAPACK
            // column order. Conjugating these entries would flip phases.
            for (int col = 0; col < d; ++col) {
                for (int row = col; row < d; ++row) {
                    matrix[col*d + row] = image[row*d + col] + label[row*d + col];
                }
            }

            // Select the lowest eigenpair by index (IL = IU = 1).
            int found = 0;
            const int error = LAPACKE_zheevr_work(
                LAPACK_COL_MAJOR, 'V', 'I', 'L', d, matrix.data(), d, 0., 0.,
                1, 1, 0., &found, energies.data(), vectors.data(), d, support.data(),
                work.data(), work.size(), real_work.data(), real_work.size(),
                int_work.data(), int_work.size());
            if (error || found != 1) {
                ++failed;
                continue;
            }
            std::copy_n(vectors.begin(), d, states + m*d);
        }
    }
    return failed;
}
