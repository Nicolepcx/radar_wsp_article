# check: session starts from the round-1 model
import os
w = load_original("model.language_model.layers.23.mlp.down_proj.weight"); (MODEL, w[:, 3063].norm().item(), w[:, 471].norm().item(), os.listdir(WORK + "/round1"))
