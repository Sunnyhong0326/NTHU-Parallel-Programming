#include "stdio.h"
#include "cuda_runtime.h"

// output given cudaDeviceProp
void OutputSpec( const cudaDeviceProp sDevProp )
{
  printf( "Device name: %s\n", sDevProp.name );
  printf( "Device Global Memory: %lu B\n", sDevProp.totalGlobalMem );
  printf( "Shared Memory per-block: %d B\n", sDevProp.sharedMemPerBlock );
  printf( "Number of Register per-block: %d\n", sDevProp.regsPerBlock );
  printf( "Warp size: %d\n", sDevProp.warpSize );
  printf( "Constant Memory: %d B\n", sDevProp.totalConstMem );
  printf( "Max thread per-block: %d\n", sDevProp.maxThreadsPerBlock );
  printf( "Max thread dim: ( %d, %d, %d )\n", sDevProp.maxThreadsDim[0], sDevProp.maxThreadsDim[1], sDevProp.maxThreadsDim[2] );
  printf( "Max grid size: ( %d, %d, %d )\n", sDevProp.maxGridSize[0], sDevProp.maxGridSize[1], sDevProp.maxGridSize[2] );
}

int main()
{
  // part1, check the number of device
  int  iDeviceCount = 0;
  cudaGetDeviceCount( &iDeviceCount );
  printf( "Number of GPU: %d\n", iDeviceCount );

  if( iDeviceCount == 0 )
  {
    printf( "No supported GPU\n" );
    return 0;
  }

  // part2, output information of each device
  for( int i = 0; i < iDeviceCount; ++ i )
  {
    printf( "\n=== Device %i ===\n", i );
    cudaDeviceProp  sDeviceProp;
    cudaGetDeviceProperties( &sDeviceProp, i );
    OutputSpec( sDeviceProp );
  }

}