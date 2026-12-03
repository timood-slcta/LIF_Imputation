# Python Imputation Benchmark on forest attributes

This project is a benchmark for an imputation project.  
 It allows multiple imputation algorithm and different encoding on three target variables: Height, Radius Increase on 5 years and Volume.  
  
 ## Générer de nouveaux masques

Règle : un seul arbre complet (référence, `1`) par groupe `npp`, `ess`, `dimess_2` ; les autres sont à imputer (`0`).

    python make_masks.py --n-masks 10 --seed 43
    python run_one_hot.py --mask-dir data/masks_random --mask-number 3 --output-dir results/mask_3

## Run benchmark 

Necessary python library:  numpy pandas scikit-learn matplotlib seaborn hyperimpute

### Files to run: 

run_no_encoding.py
run_one_hot.py
run_target_encoding_individual.py 
run target_rules.py 

plot_results.py 

  

  
  
  


