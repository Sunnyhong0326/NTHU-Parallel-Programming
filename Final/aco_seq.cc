#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include <assert.h>

#define MAX_ITER 100
#define Q 100
#define ALPHA 1.0
#define BETA 5.0
#define RHO 0.5
#define TIMES 10

// n cities
int n = 0;
// m ants
int m = 0;

typedef struct meta_data
{
    char name[10];
    char comment[50];
    char type[5];
    int num_cities;
    char edge_weight_type[10];
}meta_data_t;

typedef struct city
{
    float x, y;
}city_t;

int s;
typedef struct ant
{
    int cur_city, next_city;
    int *unvisited;

    int *tour;
    float total_dist;
    // unused in cpu version
    int *tour_index; 
}ant_t;

meta_data_t tsp_meta_data;
city_t *cities;
ant_t *ants;

float *dist;
float *pheromone;
float *delta;
float best = (double)999999;
int best_index;

void greedy_init_pheromone()
{
    ant_t ant;
    ant.cur_city = 0;
    ant.unvisited = (int*)malloc(sizeof(int)*n);
    ant.total_dist = 0;

    ant.unvisited[0] = 0;
    for(int i = 1 ; i < n ; i++)
        ant.unvisited[i] = 1;

    for(int s = 1 ; s < n ; s++){
        float min_dist = 999999999999;
        int cur_city = ant.cur_city;
        int next_city = -1;
        for(int j = 1 ; j < n ; j++) {
            if(ant.unvisited[j] && (dist[cur_city * n + j] < min_dist)){ 
                min_dist = dist[cur_city*n + j];
                next_city = j;
            }
        }
        ant.unvisited[next_city] = 0;
        ant.cur_city = next_city;
        ant.total_dist += min_dist;
    }
    ant.total_dist += dist[ant.cur_city * n + 0];

    for(int i = 0 ; i < n ; i++){
        for(int j = 0 ; j < n ; j++){
            pheromone[i * n + j] = n / ant.total_dist;
        }
    }
    printf("Greedy total dist: %f\n", ant.total_dist);
    fflush(stdout);
}
void initialize()
{
    printf("Initialize\n");
    fflush(stdout);
    dist = (float*)malloc(sizeof(float)*n*n);
    pheromone = (float*)malloc(sizeof(float)*n*n);
    delta = (float*)malloc(sizeof(float)*n*n);
    ants = (ant_t*)malloc(sizeof(ant_t)*n);

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            dist[i * n + j] = 0;
            pheromone[i * n + j] = 0;
            delta[i * n + j] = 0;
            if (i != j)
            {
                dist[i * n + j] = sqrt(pow(fabs(cities[i].x - cities[j].x), 2) + pow(fabs(cities[i].y - cities[j].y), 2));
            }
        }
    }

    for(int k = 0 ; k < n ; k++)
    {
        ants[k].unvisited = (int*)malloc(sizeof(int)*n);
        ants[k].tour = (int*)malloc(sizeof(int)*n);
    }

    greedy_init_pheromone();
}

double fitness(int i, int j)
{
    return ((pow(pheromone[i * n + j], ALPHA) * pow((1.0 / dist[i * n + j]), BETA)));
}
int select_next_city(int k)
{
    int i = ants[k].cur_city;
    int j;
    double prefix_sum[n];
    double prod = 0.0;
    double fitness_val;

    for (j = 0; j < n; j++)
    {
        prefix_sum[j] = 0;
        if (ants[k].unvisited[j])
        {
            fitness_val = fitness(i, j);
            prefix_sum[j] = fitness_val;
            prod += fitness_val;
        }
    }
    // Note: cannot parallel
    for(int i = 1 ; i < n ; i++){
        prefix_sum[i] += prefix_sum[i-1];
    }
    assert(prod != 0.0);

    double x_select = ((double)rand() / RAND_MAX) * prod;
    for(j = 0 ; j < n ; j++) {
        if(j == 0 && x_select <= prefix_sum[j]){
            return j;
        } else if (prefix_sum[j-1] < x_select && x_select <= prefix_sum[j]) {
            return j;
        }
    }
    return j;
}

void update_pheromone()
{
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            if (i != j)
            {
                pheromone[i * n + j] *= (1.0 - RHO);

                if (pheromone[i * n + j] < 0.0)
                {
                    pheromone[i * n + j] = (1.0 / n);
                }
            }
            pheromone[i * n + j] += delta[i * n + j];
            delta[i * n + j] = 0;
        }
    }
}
void wrap_up_tour()
{
    for (int k = 0; k < n; k++)
    {
        ants[k].total_dist += dist[ants[k].tour[n-1] * n + ants[k].tour[0]];
        ants[k].cur_city = ants[k].tour[0];

        if (best > ants[k].total_dist)
        {
            best = ants[k].total_dist;
            best_index = k;
        }
        for (int j = 0; j < n; j++)
        {
            int from = ants[k].tour[j];
            int to = ants[k].tour[(j + 1) % n];
            delta[from * n + to] += 1 / ants[k].total_dist;
        }
    }
    printf("Best: %f\n", best);
    fflush(stdout);
}
void init_tour()
{
    for (int k = 0 ; k < n; k++)
    {
        ants[k].cur_city = k;
        ants[k].next_city = 0;
        for (int j = 0; j < n; j++)
        {
            ants[k].unvisited[j] = 1;
        }
        ants[k].unvisited[k] = 0;
        ants[k].tour[0] = k;
        ants[k].total_dist = 0;
    }
}
void tour_construction()
{
    int j;
    init_tour();
    for (int s = 1 ; s < n; s++)
    {
        for (int k = 0; k < n; k++)
        {
            j = select_next_city(k);

            ants[k].next_city = j;
            ants[k].unvisited[j] = 0;
            ants[k].tour[s] = j;
            ants[k].total_dist += dist[ants[k].cur_city * n + j];
            ants[k].cur_city = j;
        }
    }
    wrap_up_tour();
}
void free_resources()
{
    for(int k = 0; k < n ; k++){
        free(ants[k].tour);
        free(ants[k].unvisited);
    }
    free(cities);
    free(ants);
    free(dist);
    free(pheromone);
    free(delta);
}
void input(char *filename)
{
    FILE* inputFile = fopen(filename, "rb");
    char token[40];
    int num;

    for(int i = 0; i < 6 ; i++){
        fscanf(inputFile, "%s : ", token);
        if (strcmp(token, "NAME") == 0) {
            fgets(tsp_meta_data.name, sizeof(tsp_meta_data.name), inputFile);
        } else if (strcmp(token, "COMMENT") == 0) {
            fgets(tsp_meta_data.comment, sizeof(tsp_meta_data.comment), inputFile);
        } else if (strcmp(token, "TYPE") == 0) {
            fgets(tsp_meta_data.type, sizeof(tsp_meta_data.type), inputFile);
        } else if (strcmp(token, "DIMENSION") == 0) {
            fscanf(inputFile, "%d\n", &tsp_meta_data.num_cities);
        } else if (strcmp(token, "EDGE_WEIGHT_TYPE") == 0) {
            fgets(tsp_meta_data.edge_weight_type, sizeof(tsp_meta_data.edge_weight_type), inputFile);
        } else if (strcmp(token, "NODE_COORD_SECTION") == 0){
            fscanf(inputFile, "\n");
        }
    }

    n = tsp_meta_data.num_cities;
    cities = (city_t*)malloc(sizeof(city_t) * n);

    for(int i = 0 ; i < n ; i++) {
        fscanf(inputFile, "%d %f %f\n", &num, &cities[i].x, &cities[i].y);
    }
}
void print_config()
{
    printf("NAME: %s", tsp_meta_data.name);
    fflush(stdout);
    printf("COMMENT: %s", tsp_meta_data.comment);
    fflush(stdout);
    printf("TYPE: %s", tsp_meta_data.type);
    fflush(stdout);
    printf("DIMENSION: %d\n", tsp_meta_data.num_cities);
    fflush(stdout);
    printf("EDGE_WEIGHT_TYPE: %s", tsp_meta_data.edge_weight_type);
    fflush(stdout);
    for(int i = 0 ; i < n ; i++){
        printf("%d %f %f\n", i, cities[i].x, cities[i].y);
        fflush(stdout);
    }
}
bool check()
{
    int visited[n];
    for(int i = 0 ; i < n ; i++)
        visited[i] = 0;
    for(int i = 0 ; i < n ; i++){
        int cur_city = ants[best_index].tour[i];
        if (visited[cur_city])
            return false;
        visited[cur_city] = 1;
    }
    return true;
}
int main(int argc, char *argv[])
{
    if (argc < 1)
        return 1;
        
    input(argv[1]);
    print_config();
    initialize();

    for(int i = 0 ; i < MAX_ITER ; i++)
    {
        srand(time(NULL));
        tour_construction();
        update_pheromone();
    }
    printf("Best tour:\n");
    fflush(stdout);
    for (int i = 0; i < n; i++)
    {
        printf("%d\n", ants[best_index].tour[i]);
        fflush(stdout);
    }
    bool is_valid = check();
    if (is_valid){
        printf("Tour is valid\n");
        fflush(stdout);

    }
    else {
        printf("Tour is not valid\n");
        fflush(stdout);
    }
    printf("Total dist: %f\n", best);
    fflush(stdout);
    free_resources();
    return 0;
}