# CL regression on dummy data

A first test of cervical length (CL) regression with Jacob's model code. It uses random data, because we don't have the real data yet.

Jacob's files are not changed. These files are new:

| File | What it does |
|---|---|
| `train_cl_dummy.py` | Trains and tests the model, prints the results |
| `confs/training_confs/cl_regression_dummy.yaml` | All settings |
| `dataloader/dummy_dataset.py` | The dummy data |
| `models/DummyBackbone.py` | A tiny CNN that stands in for UltraDINO |

## The model

```
images -> DummyBackbone -> PregnancyTransformer -> RegressionHead -> one CL (mm) per pregnancy
```

- `DummyBackbone`: a small CNN with the same interface as the UltraDINO ViT. It runs on a laptop CPU.
- `PregnancyTransformer` (Jacob's): combines all images of a pregnancy into one feature vector.
- `RegressionHead` (Jacob's): the regression head on top. It starts at 0, so before training it predicts the mean CL of the training set.
- Loss: Jacob's `ModelLoss` with L1 loss, so the error is in mm. Pregnancies without a CL are skipped.

## The dummy data

- 600 pregnancies: 420 train, 90 validation, 90 test. Each has 1 to 4 images.
- Images are 64 x 64 pixels with 1 channel, like the real grayscale images (which are 224 x 224).
- Each pregnancy gets a CL in mm: random, mean 35, SD 8, between 5 and 60.
- Each image is random noise plus a bright line. The line length follows the CL, with a small error per image. So the model can learn the CL from the images.
- 10% of the pregnancies have no CL (label 0, mask False), like CL = 0 in the real data.
- The batches have the same keys and shapes as Jacob's `CollateFn` (I checked this). So the model and loss code don't change when we switch to the real data.

## How to run

Install once (Python 3.9 or newer):

```
pip install torch numpy omegaconf
```

Then:

```
cd C:\Masters\multidino-preterm-main
python train_cl_dummy.py
```

It prints the error per epoch and the test result. It saves the best model, the test predictions (CSV) and the config in `runs\cl_regression_dummy\`.

You can change any setting from the command line, for example:

```
python train_cl_dummy.py training.epochs=5
python train_cl_dummy.py data.draw_line=false
python train_cl_dummy.py data.min_images=1 data.max_images=1 info.name=image_level
```

## My test results

MAE = mean absolute error: the average difference between the predicted and the true CL.
Baseline = always predict the mean CL of the training set.

| Run | Test MAE | Baseline MAE |
|---|---|---|
| Default (1 to 4 images per pregnancy) | 2.49 mm | 6.73 mm |
| Image level (`data.min_images=1 data.max_images=1`) | 3.59 mm | 6.91 mm |
| Only noise, no line (`data.draw_line=false`) | 6.78 mm | 6.73 mm |
| Frozen dummy backbone (`training.freeze_backbone=true`) | 5.74 mm | 6.73 mm |
| Hidden layer in the head (`model.head.layer_dims=[32]`) | 6.74 mm | 6.73 mm |

- Default: the model learns the CL from the images. With 5 different seeds the test MAE was 1.85 to 2.49 mm.
- Image level is worse than pregnancy level. Each label then has only one image (more measurement error), and there are fewer training images (420 instead of about 1,050).
- Only noise: no better than the baseline. So the labels don't leak into the inputs.
- Frozen: a random CNN gives weak features. Frozen UltraDINO features should be much better.
- Hidden layer: the model stays at the mean CL. See the note for Jacob below.
- The first 4 to 7 epochs can stay near the baseline (sometimes a bit above it). This is normal, because the head starts at 0.
- One run takes about 30 seconds on 2 CPU cores.
- Your numbers can be a little different on another computer (for example 2.51 instead of 2.49 mm).

## Next steps

1. On NGC, swap the dummy CNN for UltraDINO (not tested yet, because it needs the `ultradino_finetune` package):

   ```
   python train_cl_dummy.py model.backbone=ultradino "data.img_size=[224,224]" device.type=cuda training.freeze_backbone=true model.vit.weights_path=/projects/users/data/UCPH/DeepFetal/projects/preterm/other_models/weights/oversampled_vitb16_xfold.pth
   ```

2. Swap the dummy data for the real data (`PreTermDataset` with the `CL` column). Things to check:
   - `PreTermDataset` takes the pregnancy label from the first image of the pregnancy. For CL we need to choose: the first image, the mean or the shortest CL.
   - `get_mean_std` uses all rows, also rows with CL = 0 (missing). For CL this pulls the mean down.
   - CL in mm depends on the pixel size, so add `physical_delta_x` and `physical_delta_y` as `img_data`, like in `baseline.yaml`.

## Note for Jacob

`RegressionHead` sets all its weights to 0 at the start. With `layer_dims: []` this works. With hidden layers (for example `[32]`), the hidden layers output 0 and never get a gradient. Then the head can only learn one constant value, and no gradient reaches the backbone. In my test with `[32]`, the model stayed at the mean CL for all 30 epochs. A fix could be to set only the last layer to 0.
