#include <assert.h>
#include <stdio.h>
#include <math.h>
#include <pthread.h>

unsigned long long r;
unsigned long long k;
unsigned long long r_square;
unsigned long long pixels = 0;
int ncpus;

pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;

void* calc_pixel(void *tid){
	int *thread_id = (int*)tid;
	unsigned long long partial_sum = 0;
	for (unsigned long long x = *thread_id ; x < r ; x += ncpus){
		unsigned long long y = ceil(sqrtl(r_square - x*x));
		partial_sum += y;
		if (partial_sum % 100000 == 0 || (x + ncpus) >= r-1)
			partial_sum %= k;
	}
	pthread_mutex_lock(&mutex);
	pixels += partial_sum;
	pthread_mutex_unlock(&mutex);

	pthread_exit(NULL);
}

int main(int argc, char** argv) {
	if (argc != 3) {
		fprintf(stderr, "must provide exactly 2 arguments!\n");
		return 1;
	}
	r = atoll(argv[1]);
	k = atoll(argv[2]);
	r_square = r*r;

	int rc;
	cpu_set_t cpuset;
	sched_getaffinity(0, sizeof(cpuset), &cpuset);
	ncpus = CPU_COUNT(&cpuset);
	
	pthread_t thread[ncpus];
	int thread_ids[ncpus];
	pthread_mutex_init(&mutex, 0);
	
	for(int tid = 0 ; tid < ncpus ; tid++){
		thread_ids[tid] = tid;
		rc = pthread_create(&thread[tid], NULL, calc_pixel, (void*)&thread_ids[tid]);
		if(rc){
			printf("ERROR to create thread %d!\n", tid);
			exit(-1);
		}
	}

	for(int tid = 0 ; tid < ncpus ; tid++){
		rc = pthread_join(thread[tid], NULL);
		if(rc){
			printf("ERROR to join thread %d!", tid);
			exit(-1);
		}
	}
	printf("%llu\n", (4 * pixels) % k);
	pthread_mutex_destroy(&mutex);
	pthread_exit(NULL);
}
