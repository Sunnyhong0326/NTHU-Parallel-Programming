#include <assert.h>
#include <stdio.h>
#include <math.h>
#include <limits.h>
#include <unistd.h>
#include <omp.h>
#include <mpi.h>

int main(int argc, char** argv) {
	if (argc != 3) {
		fprintf(stderr, "must provide exactly 2 arguments!\n");
		return 1;
	}
	MPI_Init(&argc, &argv);
    int rank, size;
    char hostname[HOST_NAME_MAX];

    assert(!gethostname(hostname, HOST_NAME_MAX));
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &size);
	// printf("rank: %d, size: %d\n", rank, size);
	unsigned long long sum;
	unsigned long long r = atoll(argv[1]);
	unsigned long long k = atoll(argv[2]);
	unsigned long long r_square = r*r;
	unsigned long long pixels = 0;
	#pragma omp parallel
	{
		#pragma omp for schedule(guided, 1000) reduction(+:pixels)
		for (unsigned long long x = rank; x < r; x += size) {
			unsigned long long y = ceil(sqrtl(r_square - x*x));
			pixels += y;
			if (x % 10000 == 0 || (x + size) >= r)
				pixels %= k;
		}
	}
	pixels %= k;
	MPI_Reduce(&pixels, &sum, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
	if (rank == 0){
		printf("%llu\n", (4*sum)%k);
	}
	MPI_Finalize();
}
