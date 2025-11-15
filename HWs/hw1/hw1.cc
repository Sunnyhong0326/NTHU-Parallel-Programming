#include <cstdio>
#include <cstdlib>
#include <mpi.h>
#include <string.h>
#include <boost/sort/spreadsort/float_sort.hpp>
// #include <algorithm>

#define LOW 0
#define HIGH 1
// #define ARR_MAX_SIZE 536869888

void mergetwo(float *&local, int local_size, float *neighbor, int neighbor_size, float *&temp, int high_low)
{
    if (high_low == LOW)
    {
        int local_idx = 0, neighbor_idx = 0;
        for (int i = 0; i < local_size; i++)
        {
            if (local_idx < local_size && neighbor_idx < neighbor_size)
            {
                if (local[local_idx] < neighbor[neighbor_idx])
                    temp[i] = local[local_idx++];
                else
                    temp[i] = neighbor[neighbor_idx++];
            }
            else if (local_idx < local_size)
            {
                temp[i] = local[local_idx++];
            }
            else
            {
                temp[i] = neighbor[neighbor_idx++];
            }
        }
    }
    else
    {
        int local_idx = local_size - 1, neighbor_idx = neighbor_size - 1;
        for (int i = local_size - 1; i >= 0; i--)
        {
            if (local_idx >= 0 && neighbor_idx >= 0)
            {
                if (local[local_idx] < neighbor[neighbor_idx])
                    temp[i] = neighbor[neighbor_idx--];
                else
                    temp[i] = local[local_idx--];
            }
            else if (local_idx >= 0)
            {
                temp[i] = local[local_idx--];
            }
            else
            {
                temp[i] = neighbor[neighbor_idx--];
            }
        }
    }
    
    std::swap(local, temp);
    // for (int i = 0 ; i < local_size ; i++){
    //     local[i] = temp[i];
    // }
}

void Odd_Even_Sort_MPI(MPI_Comm comm,
                       int total_proc,
                       int even_size,
                       int overflow_thred,
                       int rank,
                       float *&local_arr,
                       float *&local_arr_buf,
                       int local_arr_size)
{
    int right_size = ((rank + 1) < overflow_thred) ? even_size : even_size + 1;
    int left_size = ((rank - 1) < overflow_thred) ? even_size : even_size + 1;
    
    float *right_tmp = (float *)malloc(sizeof(float) * right_size);
    float *left_tmp = (float *)malloc(sizeof(float) * left_size);
    int first_time = 1;
    for (int i = 1; i <= total_proc + 1; i++)
    {
        int is_swap = 0;
        if ((rank + i) % 2 && (rank + 1) < total_proc) // low rank
        {
            MPI_Sendrecv(local_arr, local_arr_size, MPI_FLOAT, rank + 1, 1, right_tmp, right_size, MPI_FLOAT, rank + 1, 1, comm, MPI_STATUS_IGNORE);
            if (local_arr[local_arr_size - 1] > right_tmp[0])
            {
                mergetwo(local_arr, local_arr_size, right_tmp, right_size, local_arr_buf, LOW);
                is_swap = 1;
            }
        }
        else if ((rank + i) % 2 == 0 && (rank - 1) >= 0) // high rank
        {
            MPI_Sendrecv(local_arr, local_arr_size, MPI_FLOAT, rank - 1, 1, left_tmp, left_size, MPI_FLOAT, rank - 1, 1, comm, MPI_STATUS_IGNORE);
            if (local_arr[0] < left_tmp[left_size - 1])
            {
                mergetwo(local_arr, local_arr_size, left_tmp, left_size, local_arr_buf, HIGH);
                is_swap = 1;
            }
        }
        int sum = 0;
        MPI_Allreduce(&is_swap, &sum, 1, MPI_INT, MPI_SUM, comm);
        if (sum == 0 and !first_time)
            break;
        first_time = 1;
    }
    free(left_tmp);
    free(right_tmp);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int arr_size = atoi(argv[1]);
    char *input_filename = argv[2];
    char *output_filename = argv[3];

    MPI_Comm comm = MPI_COMM_WORLD;

    if (arr_size < size)
    {
        int ranges[][3] = {{arr_size, size - 1, 1}};
        MPI_Group orig_group, new_group;
        MPI_Comm_group(MPI_COMM_WORLD, &orig_group);
        MPI_Group_range_excl(orig_group, 1, ranges, &new_group);
        MPI_Comm_create(MPI_COMM_WORLD, new_group, &comm);
        if (comm == MPI_COMM_NULL)
        {
            MPI_Finalize();
            return 0;
        }
        size = arr_size;
    }
    int total_overflow = arr_size % size;
    // the threshold of rank number whose data partition is other's + 1
    const int overflow_thred = size - total_overflow;
    const int even_size = arr_size / size;
    int partition_size = (rank < overflow_thred) ? even_size : even_size + 1;

    MPI_File input_file, output_file;

    float *data = (float *)malloc(sizeof(float) * partition_size);
    float *data_buffer = (float *)malloc(sizeof(float) * partition_size);
    const int offset = (rank < overflow_thred) ? rank * even_size : rank * even_size + rank - overflow_thred;

    MPI_File_open(comm, input_filename, MPI_MODE_RDONLY, MPI_INFO_NULL, &input_file);
    MPI_File_read_at(input_file, sizeof(float) * offset, data, partition_size, MPI_FLOAT, MPI_STATUS_IGNORE);
    MPI_File_close(&input_file);

    boost::sort::spreadsort::float_sort(data, data + partition_size);
    Odd_Even_Sort_MPI(comm, size, even_size, overflow_thred, rank, data, data_buffer, partition_size);

    MPI_File_open(comm, output_filename, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &output_file);
    MPI_File_write_at(output_file, sizeof(float) * offset, data, partition_size, MPI_FLOAT, MPI_STATUS_IGNORE);
    MPI_File_close(&output_file);

    MPI_Finalize();
    return 0;
}
