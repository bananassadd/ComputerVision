# Explainable Facial Expression Recognition

A CNN that classifies face images into seven emotions (angry, disgust, fear, happy, neutral, sad, surprise), with Grad-CAM heat maps showing which parts of the face it used. We trained it from scratch in PyTorch on FER2013.

Computer Vision course project by Banan Assad, Zeina Al-Shalaby and Mohammad Khalaf.

## Try the demo

1. Download [`final_model (2).pth`](final_model%20(2).pth) from this repo.
2. [Open the demo in Colab](https://colab.research.google.com/github/bananassadd/ComputerVision/blob/main/Milestone3_demo.ipynb) and choose *Run all*.
3. When the second cell asks for a file, upload the weights.
4. Open the `gradio.live` link printed by the last cell, add a photo or use the webcam, and press *Analyse*.

You get the probability of each emotion, the heat map, and a quick check of whether the heat map holds up for that image. Clear, front-facing photos work best. If no face is found, the demo uses the whole image and shows a warning, so ignore the prediction in that case.

It also runs in local Jupyter if PyTorch, torchvision and matplotlib are installed. Keep the weights in the same folder as the notebook. A GPU isn't needed for the demo.

The `gradio.live` link is public while the notebook is running, so be careful who you share it with.

## Results

On the 7,178 FER2013 test images the final model gets **68.0% accuracy**, 0.648 macro-F1 and 0.922 macro AUC. Happy (F1 0.88) and surprise (0.78) are the easiest, fear (0.49) is the hardest.

We compared three ways of weighting the loss for rare classes:

| Weighting | Test accuracy | Macro-F1 | Disgust recall |
|---|---|---|---|
| Plain (final model) | 68.00% | 0.648 | 0.468 |
| Square root | 68.17% | 0.657 | 0.613 |
| Full | 66.27% | 0.619 | 0.658 |

Plain was picked on validation macro-F1, before looking at the test results.

Before training we removed 1,064 duplicate training images and 703 that also appear in the test set.

## Files

| File | What it is |
|---|---|
| [`Milestone3_demo.ipynb`](Milestone3_demo.ipynb) | the demo |
| [`Milestone2_final (1).ipynb`](Milestone2_final%20(1).ipynb) | data cleaning, training, evaluation and Grad-CAM |
| [`final_model (2).pth`](final_model%20(2).pth) | trained weights |
| [`Results (1).zip`](Results%20(1).zip) | plots, training logs and metrics |
| [`Final_Technical_Report.docx`](Final_Technical_Report.docx) | final report |
| [`ComputerVision_Presentation.pptx`](ComputerVision_Presentation.pptx) | slides |
| [`Milestone2_Report_final (1).docx`](Milestone2_Report_final%20(1).docx) | Milestone 2 report |
| [`Explainable Facial Expression Recognition (1).docx`](Explainable%20Facial%20Expression%20Recognition%20(1).docx) | Milestone 1 proposal |

## Training it again

Run the Milestone 2 notebook in Colab with a GPU. It downloads FER2013 from Kaggle by itself and trains all three versions, about 18 minutes each on our runs. The weights and plots are saved in `results/`.

## Limitations

FER2013 labels are noisy, we trained each version only once, and we couldn't check fairness because the dataset has no age, gender or ethnicity information. We also haven't measured accuracy on webcam photos. The model reads visible expressions, not what someone actually feels, and shouldn't be used to make decisions about people.
