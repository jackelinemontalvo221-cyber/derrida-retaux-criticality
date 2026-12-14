set -e
python3 dr_numerics.py --case tp --m 4 --a 2 --nmax 10000 --cK 15 --out results/tp4_n10000.npz --log_every 2500
python3 dr_numerics.py --case tp --m 2 --a 3 --nmax 10000 --cK 20 --out results/tp2a3_n10000.npz --log_every 2500
echo A2_1_DONE
