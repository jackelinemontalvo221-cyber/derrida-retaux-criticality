set -e
python3 dr_numerics.py --case tp --m 5 --a 2 --nmax 10000 --cK 15 --out results/tp5_n10000.npz --log_every 2500
python3 dr_numerics.py --case geo2 --nmax 10000 --cK 20 --out results/geo2_n10000.npz --log_every 2500
echo A2_2_DONE
