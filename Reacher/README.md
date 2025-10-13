# Installation
Add your WandB API key and Project to `wandb_info.txt` and build the container:
```
	apptainer build distillation.sif recipe.def
```

Create the datasets:
```
	apptainer run --nv distillation.sif python collect_data.py
```



# Train
Run distillation
```
	apptainer run --nv distillation.sif python -m offline.train_bc_agent --seed=0 --env_name=reacher_base_c4 --channels 64 64 --ensemble_size=1
```

The following datasets are associated with Figure 1 and Table 1 of the paper:
- reacher_base_c4 (Subgroup C4)
- reacher_base_c2 (Subgroup C2)
- reacher_base_c8 (Subgroup C8) 

and Figure 2 and Table 2:
- reacher_base (Called 'Training Contexts')
- reacher_base_da (Called 'Training Contexts + C4')
- reacher_base_random (Called 'Training Contexts + Random')


# Acknowledgment
Code is mostly adapted from [the gen_dgrl repo](https://github.com/facebookresearch/gen_dgrl)
