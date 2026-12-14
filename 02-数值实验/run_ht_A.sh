set -e
for spec in "3 0 3" "4 0 3" "6 0.5 3"; do set -- $spec
python3 dr_numerics.py --case ht --alpha $1 --amp $2 --omega $3 --K0 100000 --nmax 10000 --cK 20 --split 64 --snaps 1000,10000 --out results/ht_a$1_amp$2_w$3_n10000.npz --log_every 2500
done; echo A_DONE
