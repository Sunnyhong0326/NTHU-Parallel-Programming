#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <curand_kernel.h>
#include <curand.h>
#include <limits.h>
#include <time.h>
#include <thrust/scan.h>
#include <thrust/device_ptr.h>

#define MAX_ITER 20
#define Q 100
#define ALPHA 1.0
#define BETA 2.0
#define RHO 0.5
#define THREADS_PER_BLOCK 1024
#define ELEMENTS_PER_BLOCK 2048
#define NUM_BANKS 16 
#define LOG_NUM_BANKS 4 
#define CONFLICT_FREE_OFFSET(n) ((n) >> NUM_BANKS + (n) >> (2 * LOG_NUM_BANKS)) 
#define EPSILON 1000
int n = 0;
int NC = 0;
int t = 0;
float max_dist = 0;
typedef struct meta_data
{
    char name[10];
    char comment[50];
    char type[5];
    int num_cities;
    char edge_weight_type[10];
} meta_data_t;

typedef struct city
{
    float x, y;
} city_t;

typedef struct ant
{
    int cur_city, next_city;
    // int *unvisited;
    // int *tour;
    // int *tour_index;
    float total_dist;
} ant_t;

meta_data_t tsp_meta_data;
city_t *cities;
ant_t *ants;

float *dist;
float *pheromone;
float *delta;
// int *best;
// int best_index;

int s;
int best = INT_MAX;
int bestIndex;
int *best_tour;
int greedy_best = INT_MAX;

double timeDiff(struct timespec start, struct timespec end){
    // function used to measure time in nano resolution
    float output;
    float nano = 1000000000.0;
    if(end.tv_nsec < start.tv_nsec) output = ((end.tv_sec - start.tv_sec -1)+(nano+end.tv_nsec-start.tv_nsec)/nano);
    else output = ((end.tv_sec - start.tv_sec)+(end.tv_nsec-start.tv_nsec)/nano);
    return output;
}

__global__ void generateRandomNumbers(float *array, int seed, float *d_prob_scan, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int rngSeed = tid + seed;
    
    if (tid >= n)
        return;
    curandState state;
    curand_init(rngSeed, 0, 0, &state);

    array[tid] = curand_uniform(&state) * d_prob_scan[tid*n + n-1]; // Adjust modulus based on your requirement
}

__global__ void get_next_city_index(int *next_city_index, float *prefix, float *random_num_arr, int n)
{
    int k = blockIdx.y * blockDim.y + threadIdx.y; // kth ant
    int j = blockIdx.x * blockDim.x + threadIdx.x; // jth element
    if (k >= n || j >= n)
        return;
    float random_num = random_num_arr[k];

    if (j == 0 && random_num <= prefix[k * n + j]){
        next_city_index[k] = j;
    }
    if (random_num > prefix[k * n + j - 1] && random_num <= prefix[k * n + j]){
        next_city_index[k] = j;
    } 
}
__global__ void select_next(
    int *next_city_index, 
    ant_t *d_ants, 
    float *d_dist, 
    int *d_unvisited, 
    int *d_tour, 
    int *d_tour_index,
    int n, int s)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x; // kth ant
    if (k >= n)
        return;
        
    int select_j = next_city_index[k];

    d_ants[k].next_city = select_j;
    d_ants[k].total_dist += d_dist[d_ants[k].cur_city * n + select_j];
    d_tour_index[k * n + d_ants[k].cur_city] = select_j;
    d_tour[k * n + s] = select_j;
    d_unvisited[k * n + select_j] = 0;
    d_ants[k].cur_city = select_j;
}

__global__ void init_tour(ant_t *d_ants, int *d_tour, int *d_tour_index, int *d_unvisited, int n)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n)
        return;

    d_ants[k].cur_city = k;
    d_ants[k].next_city = -1;
    for (int i = 0; i < n; i++)
    {
        d_unvisited[k * n + i] = 1;
        d_tour_index[k * n + i] = 0;
        d_tour[k * n + i] = -1;
    }
    d_unvisited[k * n + k] = 0;
    d_tour[k * n] = k;
    
    d_ants[k].total_dist = 0;
}

__global__ void calc_fitness(float *d_fitness, float *d_dist, float *d_pheromone, int n, float normalize)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n)
        return;
    int id = i * n + j;
    

    d_fitness[id] = pow(d_pheromone[id], ALPHA) * pow((normalize / d_dist[id]), BETA);
    if (d_fitness[id] <= 0)
        d_fitness[id] = 1/n;
    
}
__global__ void prescan_arbitrary(float *input, int n, int powerOfTwo)
{
	extern __shared__ float temp[];// allocated on invocation
	int threadID = threadIdx.x;
    int k = blockIdx.x;
    float first_element1, first_element2;

	int ai = threadID;
	int bi = threadID + (n / 2);
	int bankOffsetA = CONFLICT_FREE_OFFSET(ai);
	int bankOffsetB = CONFLICT_FREE_OFFSET(bi);

    first_element1 = input[k * n + ai];
    first_element2 = input[k * n + bi];

	if (threadID < n) {
		temp[ai + bankOffsetA] = input[k * n + ai];
		temp[bi + bankOffsetB] = input[k * n + bi];
	}
	else {
		temp[ai + bankOffsetA] = 0;
		temp[bi + bankOffsetB] = 0;
	}
	

	int offset = 1;
	for (int d = powerOfTwo >> 1; d > 0; d >>= 1) // build sum in place up the tree
	{
		__syncthreads();
		if (threadID < d)
		{
			int ai = offset * (2 * threadID + 1) - 1;
			int bi = offset * (2 * threadID + 2) - 1;
			ai += CONFLICT_FREE_OFFSET(ai);
			bi += CONFLICT_FREE_OFFSET(bi);

			temp[bi] += temp[ai];
		}
		offset *= 2;
	}

	if (threadID == 0) {
		temp[powerOfTwo - 1 + CONFLICT_FREE_OFFSET(powerOfTwo - 1)] = 0; // clear the last element
	}

	for (int d = 1; d < powerOfTwo; d *= 2) // traverse down tree & build scan
	{
		offset >>= 1;
		__syncthreads();
		if (threadID < d)
		{
			int ai = offset * (2 * threadID + 1) - 1;
			int bi = offset * (2 * threadID + 2) - 1;
			ai += CONFLICT_FREE_OFFSET(ai);
			bi += CONFLICT_FREE_OFFSET(bi);

			float t = temp[ai];
			temp[ai] = temp[bi];
			temp[bi] += t;
		}
	}
	__syncthreads();

	if (threadID < n) {
		input[k * n + ai] = temp[ai + bankOffsetA] + first_element1;
		input[k * n + bi] = temp[bi + bankOffsetB] + first_element2;
	}
}

int nextPowerOfTwo(int x) {
	int power = 1;
	while (power < x) {
		power *= 2;
	}
	return power;
}
void scanSmallDeviceArray(float *d_in, int length) {
	int powerOfTwo = nextPowerOfTwo(length);
    // printf("%d\n", (length+1)/2);
	prescan_arbitrary << <n, (length + 1) / 2, 2 * powerOfTwo * sizeof(float) >> >(d_in, length, powerOfTwo);
}

__global__ void wrap_up_tour(float *delta, ant_t *ants, float *d_dist, int *d_best, int *d_tour, int *bestIndex, int n)
{
    int k = threadIdx.x + blockIdx.x * blockDim.x;
    if (k < n)
    {
        ants[k].total_dist += d_dist[ants[k].cur_city * n + d_tour[k * n + 0]];
        // printf("total dist: %f\n", ants[k].total_dist);
        ants[k].cur_city = d_tour[k * n + 0];

        int temp = *d_best;
        int total = ants[k].total_dist;
        atomicMin(d_best, total);
        if (*d_best != temp)
        {
            *bestIndex = k;
        }
        for(int i = 0; i < n;i++){
			int first = d_tour[k * n + i];
			int second = d_tour[k * n + (i + 1) % n];
			atomicAdd(&delta[first * n + second], Q / ants[k].total_dist);
		}
    }
}
__global__ void updatePheromone(float *d_pheromone, float *d_delta, int n)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < n)
    {
        for (int s = 0; s < n; s++)
        {
            if (id != s)
            {
                d_pheromone[id * n + s] *= (1.0 - RHO);

                if (d_pheromone[id * n + s] < 0.0)
                {
                    d_pheromone[id * n + s] = (1.0 / n);
                }
            }
            d_pheromone[id * n + s] += d_delta[id * n + s];
            d_delta[id * n + s] = 0;
        }
    }
}

void input(char *filename)
{
    FILE *inputFile = fopen(filename, "rb");
    char token[40];
    int num;

    for (int i = 0; i < 6; i++)
    {
        fscanf(inputFile, "%s : ", token);
        if (strcmp(token, "NAME") == 0)
        {
            fgets(tsp_meta_data.name, sizeof(tsp_meta_data.name), inputFile);
        }
        else if (strcmp(token, "COMMENT") == 0)
        {
            fgets(tsp_meta_data.comment, sizeof(tsp_meta_data.comment), inputFile);
        }
        else if (strcmp(token, "TYPE") == 0)
        {
            fgets(tsp_meta_data.type, sizeof(tsp_meta_data.type), inputFile);
        }
        else if (strcmp(token, "DIMENSION") == 0)
        {
            fscanf(inputFile, "%d\n", &tsp_meta_data.num_cities);
        }
        else if (strcmp(token, "EDGE_WEIGHT_TYPE") == 0)
        {
            fgets(tsp_meta_data.edge_weight_type, sizeof(tsp_meta_data.edge_weight_type), inputFile);
        }
        else if (strcmp(token, "NODE_COORD_SECTION") == 0)
        {
            fscanf(inputFile, "\n");
        }
    }

    n = tsp_meta_data.num_cities;
    cities = (city_t *)malloc(sizeof(city_t) * n);

    for (int i = 0; i < n; i++)
    {
        fscanf(inputFile, "%d %f %f\n", &num, &cities[i].x, &cities[i].y);
    }
}
bool check()
{
    int visited[n];
    for(int i = 0 ; i < n ; i++)
        visited[i] = 0;
    for(int i = 0 ; i < n ; i++){
        int cur_city = best_tour[i];
        if (visited[cur_city])
            return false;
        visited[cur_city] = 1;
    }
    return true;
}
void output(char *filename)
{
    FILE *outputfile = fopen(filename, "w");
    fprintf(outputfile, "Greedy dist: %d\n", greedy_best);
    fprintf(outputfile, "Best dist: %d\n", best);
    fprintf(outputfile, "Best Tour:\n");
    for(int i = 0 ; i < n ; i++){
        fprintf(outputfile, "%d ", best_tour[i]);
    }
    bool isValid = check();
    if (isValid)
        fprintf(outputfile, "\nTour is valid");
    else
        fprintf(outputfile, "\nTour is not valid");
}
void greedy_init_pheromone()
{
    ant_t ant;
    ant.cur_city = 0;
    int *unvisited = (int *)malloc(sizeof(int) * n);
    ant.total_dist = 0;

    unvisited[0] = 0;
    for (int i = 1; i < n; i++)
        unvisited[i] = 1;

    for (int s = 1; s < n; s++)
    {
        float min_dist = 999999999999;
        int cur_city = ant.cur_city;
        int next_city = -1;
        for (int j = 1; j < n; j++)
        {
            if (unvisited[j] && (dist[cur_city * n + j] < min_dist))
            {
                min_dist = dist[cur_city * n + j];
                next_city = j;
            }
        }
        unvisited[next_city] = 0;
        ant.cur_city = next_city;
        ant.total_dist += min_dist;
    }
    ant.total_dist += dist[ant.cur_city * n + 0];

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            pheromone[i * n + j] = n / ant.total_dist;
        }
    }
    greedy_best = ant.total_dist;
    // printf("Greedy total dist: %f\n", ant.total_dist);
    // fflush(stdout);
}
void initialize()
{
    dist = (float *)malloc(sizeof(float) * n * n);
    pheromone = (float *)malloc(sizeof(float) * n * n);
    delta = (float *)malloc(sizeof(float) * n * n);
    ants = (ant_t *)malloc(sizeof(ant_t) * n);

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            dist[i * n + j] = 0;
            pheromone[i * n + j] = 1.0f / n;
            delta[i * n + j] = 0;
            if (i != j)
            {
                dist[i * n + j] = sqrt(pow(fabs(cities[i].x - cities[j].x), 2) + pow(fabs(cities[i].y - cities[j].y), 2));
                if (dist[i * n + j] > max_dist){
                    max_dist = dist[i*n+j];
                }
            }
        }
    }
    max_dist *= 10;
    best_tour = (int *)malloc(sizeof(int) * n);
    greedy_init_pheromone();
}

void print_config()
{
    printf("NAME: %s", tsp_meta_data.name);
    printf("COMMENT: %s", tsp_meta_data.comment);
    printf("TYPE: %s", tsp_meta_data.type);
    printf("DIMENSION: %d\n", tsp_meta_data.num_cities);
    printf("EDGE_WEIGHT_TYPE: %s", tsp_meta_data.edge_weight_type);
    for (int i = 0; i < n; i++)
    {
        printf("%d %f %f\n", i, cities[i].x, cities[i].y);
        fflush(stdout); 
    }
}

__global__ void calc_prob(float *d_prob, float *d_fitness, ant_t *d_ants, int *d_unvisited, int n)
{
    int k = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n || i >= n)
        return;

    int cur_city = d_ants[k].cur_city;
    
    if (d_unvisited[k * n + i] == 0)
        d_prob[k * n + i] = 0;
    else
        d_prob[k * n + i] = d_fitness[cur_city * n + i];
}
void debug_int(int *ptr)
{
    int *h_ptr = (int *)malloc(sizeof(int) * n * n);
    cudaMemcpy(h_ptr, ptr, sizeof(int)* n * n , cudaMemcpyDeviceToHost);
    printf("debug int:\n");
    fflush(stdout);
    for(int i = 0 ; i < n ; i++){
        for(int j = 0 ; j < n ; j++){
            printf("%d ", h_ptr[i*n+j]);
            fflush(stdout);
        }
        printf("\n");
        fflush(stdout);
    }
}
void debug_float(float *ptr)
{
    float *h_ptr = (float *)malloc(sizeof(float) * n * n);
    cudaMemcpy(h_ptr, ptr, sizeof(float)* n * n , cudaMemcpyDeviceToHost);
    printf("debug float:\n");
    fflush(stdout);
    for(int i = 0 ; i < n ; i++){
        for(int j = 0 ; j < n ; j++){
            printf("%f ", h_ptr[i*n+j]);
            fflush(stdout);
        }
        printf("\n");
        fflush(stdout);
    }
}
void debug_ant(ant_t *ptr)
{
    ant_t *h_ptr = (ant_t *)malloc(sizeof(ant_t) * n);
    cudaMemcpy(h_ptr, ptr, sizeof(ant_t)* n , cudaMemcpyDeviceToHost);
    printf("debug ant:\n");
    fflush(stdout);
    for(int i = 0 ; i < n ; i++){
        printf("ant %d\n", i);
        fflush(stdout);
        printf("cur_city: %d\n", h_ptr[i].cur_city);
        fflush(stdout);
        printf("next_city: %d\n", h_ptr[i].next_city);
        fflush(stdout);
        printf("total_dist: %f\n", h_ptr[i].total_dist);
        fflush(stdout);
    }

}
void aco_gpu()
{
    initialize();
    
    float *d_dist, *d_pheromone, *d_delta, *d_fitness, *d_prob_scan, *d_generate_prob;
    int *d_best, *d_best_index, *d_next_city_index;
    // ant attributes
    int *d_unvisited, *d_tour, *d_tour_index;
    ant_t *d_ants;
    city_t *d_cities;
    curandState *d_state;

    cudaMalloc((void **)&d_dist, sizeof(float) * n * n);
    cudaMalloc((void **)&d_pheromone, sizeof(float) * n * n);
    cudaMalloc((void **)&d_delta, sizeof(float) * n * n);
    cudaMalloc((void **)&d_fitness, sizeof(float) * n * n);
    cudaMalloc((void **)&d_prob_scan, sizeof(float) * n * n);
    cudaMalloc((void **)&d_generate_prob, sizeof(float) * n);
    cudaMalloc((void **)&d_ants, sizeof(ant_t) * n);
    cudaMalloc((void **)&d_cities, sizeof(city_t) * n);
    cudaMalloc((void **)&d_state, sizeof(curandState)* n);
    cudaMalloc((void **)&d_best, sizeof(int));
    cudaMalloc((void **)&d_best_index, sizeof(int));
    cudaMalloc((void **)&d_next_city_index, sizeof(int) * n);
    cudaMalloc((void **)&d_unvisited, sizeof(int)* n * n);
    cudaMalloc((void **)&d_tour, sizeof(int) * n * n);
    cudaMalloc((void **)&d_tour_index, sizeof(int) * n * n);

    cudaMemcpy(d_best, &best, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ants, ants, sizeof(ant_t)* n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cities, cities, sizeof(city_t) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dist, dist, sizeof(float) * n * n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pheromone, pheromone, sizeof(float) * n * n, cudaMemcpyHostToDevice);

    dim3 threads_per_block(32, 32, 1);
    dim3 blocks_per_grid((n - 1) / 32 + 1, (n - 1) / 32 + 1, 1);

    for (int r = 0; r < MAX_ITER; r++)
    {
        init_tour<<<(n - 1) / 32 + 1, 32>>>(d_ants, d_tour, d_tour_index, d_unvisited, n);
        calc_fitness<<<blocks_per_grid, threads_per_block>>>(d_fitness, d_dist, d_pheromone, n, 1);
        // calculate prefix sum of all ants' probability
        for(int s = 1; s < n ; s++){
            calc_prob<<<blocks_per_grid, threads_per_block>>>(d_prob_scan, d_fitness, d_ants, d_unvisited, n);
            // for(int k = 0 ; k < n; k++){
            //     // thrust::device_ptr<float> dev_ptr = thrust::device_pointer_cast(&d_prob_scan[k*n]);
            //     // thrust::inclusive_scan(dev_ptr,dev_ptr+n,dev_ptr);

            //     scanSmallDeviceArray(&d_prob_scan[k*n], n);
            //     // thrust::inclusive_scan(&d_prob_scan[k*n], &d_prob_scan[k*n] + n, &d_prob_scan[k*n]);
            // }
            scanSmallDeviceArray(d_prob_scan, n);
            int seed = r *rand();
            generateRandomNumbers<<<(n - 1) / 256 + 1, 256>>>(d_generate_prob, seed, d_prob_scan, n);
            get_next_city_index<<<blocks_per_grid, threads_per_block>>>(d_next_city_index, d_prob_scan, d_generate_prob, n);
            select_next<<<(n - 1) / 256 + 1, 256>>>(d_next_city_index, d_ants, d_dist, d_unvisited, d_tour, d_tour_index, n, s);
        }
        wrap_up_tour<<<(n - 1) / 256 + 1, 256>>>(d_delta, d_ants, d_dist, d_best, d_tour, d_best_index, n);
        updatePheromone<<<(n - 1) / 256 + 1, 256>>>(d_pheromone, d_delta, n);

        cudaMemcpy(&best, d_best, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&bestIndex, d_best_index, sizeof(int) , cudaMemcpyDeviceToHost);
        cudaMemcpy(best_tour, &d_tour[bestIndex * n], sizeof(int) * n, cudaMemcpyDeviceToHost);
    }

    cudaFree(d_dist);
    cudaFree(d_pheromone);
    cudaFree(d_delta);
    cudaFree(d_fitness);
    cudaFree(d_prob_scan);
    cudaFree(d_generate_prob);
    cudaFree(d_ants);
    cudaFree(d_state);
    cudaFree(d_best);
    cudaFree(d_best_index);
    cudaFree(d_next_city_index);
    cudaFree(d_unvisited);
    cudaFree(d_tour);
    cudaFree(d_tour_index);
}

int main(int argc, char *argv[])
{
    double total_time;
    struct timespec start_total, end_total;
    clock_gettime(CLOCK_MONOTONIC, &start_total);

    input(argv[1]);
    // print_config();
    aco_gpu();

    output(argv[2]);

    clock_gettime(CLOCK_MONOTONIC, &end_total);
    total_time = timeDiff(start_total, end_total);
    printf("Total time: %f\n", total_time);

    return 0;
}