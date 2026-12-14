set -e
python3 dr_numerics.py --case dd2 --nmax 20000 --cK 20 --snaps 100,300,1000,3000,10000,20000 --out results/dd2_n20000_cK20.npz --log_every 2000
python3 dr_numerics.py --case dd2 --nmax 6000 --cK 40 --out results/dd2_n6000_cK40.npz --log_every 2000
python3 dr_numerics.py --case tp3 --nmax 10000 --cK 20 --snaps 1000,10000 --out results/tp3_n10000_cK20.npz --log_every 2000
echo ALL1_DONE
