
# Installation
Add your WandB API key to `recipe.def` and build the container:
```
	apptainer build distillation.sif recipe.def
```

Go to [the Explore-Go repo](https://github.com/MWeltevrede/Explore-Go) and follow the instructions to train the PPO+Explore-Go teachers. 



# Train
Create datasets
```
	apptainer run --nv distillation.sif python generate_dataset.py
```


Distillation on Teacher dataset
```
	apptainer run --nv distillation.sif python distillation.py --seeds 0 --buffer teacher
```

Distillation on Mixed dataset
```
	apptainer run --nv distillation.sif python distillation.py --seeds 0 --buffer mixed --lr 0.001 --batch_size 256 --epochs 50
```

Distillation on Explore-Go dataset
```
	apptainer run --nv distillation.sif python distillation.py --seeds 0 --buffer explore_go --lr 0.001 --batch_size 512 --epochs 50
```

Behaviour Cloning on Teacher dataset
```
	apptainer run --nv distillation.sif python behaviour_cloning.py --seeds 0 --buffer teacher
```

Behaviour Cloning on Mixed dataset
```
	apptainer run --nv distillation.sif python behaviour_cloning.py --seeds 0 --buffer mixed --batch_size 256 --epochs 2
```

Behaviour Cloning on Explore-Go dataset
```
	apptainer run --nv distillation.sif python behaviour_cloning.py --seeds 0 --buffer explore_go
```

# Evaluation
Evaluate PPO+Explore-Go teacher
```
	apptainer run --nv distillation.sif python evaluate_teacher.py
```

Evaluate Distillation and/or Behaviour Cloning agents
```
	apptainer run --nv distillation.sif python evaluate.py
```

Print results
```
	apptainer run --nv distillation.sif python print_results.py
```
