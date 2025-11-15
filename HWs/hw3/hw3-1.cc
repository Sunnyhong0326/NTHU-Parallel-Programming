#include <fstream>
#include <iostream>
#include <omp.h>
#include <vector>

const int INF = ((1 << 30) - 1);

using namespace std;

int main(int argc, char **argv)
{
	double input_time, output_time, compute_time, total_time;
	if (argc != 3)
		return 0;

	ifstream input_file(argv[1], ios::in | ios::binary);
	ofstream output_file(argv[2], ios::out | ios::binary);
	ios::sync_with_stdio(false);

	int n, m;
	input_file.read((char *)&n, 4);
	input_file.read((char *)&m, 4);

	vector<vector<int>> Dist;
	Dist.resize(n);

	#pragma omp parallel for schedule(guided, 1)
	for (int i = 0; i < n; ++i)
	{
		Dist[i].resize(n, INF);
		Dist[i][i] = 0;
	}

	int source, destination, weight;
	while (input_file.read((char *)&source, 4))
	{
		input_file.read((char *)&destination, 4);
		input_file.read((char *)&weight, 4);
		Dist[source][destination] = weight;
	}
	for (int k = 0; k < n; ++k)
	{
	#pragma omp parallel for schedule(guided, 1) collapse(2)
		for (int i = 0; i < n; ++i)
		{
			for (int j = 0; j < n; ++j)
			{
				if (Dist[i][j] > Dist[i][k] + Dist[k][j] && Dist[i][k] != INF)
					Dist[i][j] = Dist[i][k] + Dist[k][j];
			}
		}
	}
	for (int i = 0; i < n; ++i)
	{
		for (int j = 0; j < n; ++j)
		{
			output_file.write((char *)&Dist[i][j], 4);
		}
	}
	return 0;
}