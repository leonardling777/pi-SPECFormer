# pi-SPECFormer

<img width="1519" height="1063" alt="image" src="https://github.com/user-attachments/assets/faa8be82-3252-4f48-a449-3e28ab5fc85f" />

A Mass Spectrometry-based Foundation Model for Decoding the Dark Proteome
π-SPECFormer, a mass-spectrometry foundation model pre-trained on 291 million spectra through a two-stage framework that combines self-supervised and PSMs-guided representation learning

π-SPECFormer supports de novo peptide sequencing, spectrum clustering and modification detection.

# Pre-training model
Two checkpoints are available: SPECFormer_stage1_pretrain_checkpoint.pth for stage 1 and SPECFormer_stage2_pretrain_checkpoint.pth for stage 2. 
Users are encouraged to try loading these pretrained weights when testing on downstream tasks, as doing so can further improve model performance and generalization.

# The usage of de novo peptide sequencing
## Preparation:
Navigate to the project directory and: 
```
conda env create -f main_env.yaml
conda activate main_env 
```
## Trainning
```
python casanovo.py \
  --mode train \
  --peak_path "/xxx/*.mgf" \
  --pretrained "SPECFormer_stage1_pretrain_checkpoint.pth" \
  --peak_path_val "/xxx/*.mgf" \
  --output /xxx/log \
  --config config.yaml
```
Notes:
--peak_path: Path to the training set .mgf file(s).
--peak_path_val: Path to the validation/test set .mgf file(s).
--pretrained: Path to the pretrained model weights. If you do not want to use pretrained weights, omit this argument.
--output: Directory for saving training logs and model checkpoints.
--config: Path to the configuration file.

## Evaluation
```
python casanovo.py \
  --mode eval \
  --model "xxx_model_path" \
  --peak_path "/xxx/*.mgf" \
  --output /xxx/log \
  --config config.yaml
```
Notes:
--model: Path to the model to be evaluated.
--peak_path: Path to the test set .mgf file(s).
--output: Directory for saving evaluation logs and results.
--config: Path to the configuration file.


## Inference
Inference results are generated directly in the current working directory. Therefore, it is recommended to change into the desired output directory before running inference.
```
python /code/casanovo_flozen_adapterV2_test/casanovo.py \
  --mode denovo \
  --model "xxx_model_path" \
  --peak_path "/xxx/*.mgf" \
  --output ./prediction.txt \
  --config /code/casanovo_flozen_adapterV2_test/config.yaml
```
Notes:
--mode denovo: Run de novo inference.
--model: Path to the model used for inference.
--peak_path: Path to the .mgf data to be inferred.
--output ./prediction.txt: Output file for inference results, saved in the current directory.
--config: Path to the configuration file.

# Citation
Tianze Ling, Tao Liu, Fan Xu, Yiming Zhang, Jun Xia, Xiansong Huang, Shaorong Chen, Linhai Xie, Rong Xu, Tingpeng Yang, Kaixuan Li, Guibin Wang, Zhendong Liang, Jun Zhu, Stan Z. Li, Fuchu He, Yu Wang, Cheng Chang. π-SPECFormer: A Mass Spectrometry-based Foundation Model for Decoding the Dark Proteome. bioRxiv 2026.11.06.764812; doi: https://doi.org/10.64898/2026.11.06.764812
