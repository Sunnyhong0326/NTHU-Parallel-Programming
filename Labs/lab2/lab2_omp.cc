#include <assert.h>
#include <stdio.h>
#include <math.h>
#include <omp.h>

int main(int argc, char** argv) {
	if (argc != 3) {
		fprintf(stderr, "must provide exactly 2 arguments!\n");
		return 1;
	}
	unsigned long long r = atoll(argv[1]);
	unsigned long long k = atoll(argv[2]);
	unsigned long long pixels = 0;
	unsigned long long r_square = r*r;
	int chunk = 1000;
	#pragma omp parallel
	{
		#pragma omp for schedule(guided, chunk) reduction(+:pixels)
		for (unsigned long long x = 0; x < r; x++) {
			unsigned long long y = ceil(sqrtl(r_square - x*x));
			pixels += y;
			if (x % 10000 == 0 || x == (r-1))
				pixels %= k;
		}
	}
	printf("%llu\n", (4 * pixels) % k);
}
