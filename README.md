# DeepLense Classification Project

This project explores and compares different deep learning architectures for classifying dark matter substructures using strong gravitational lensing data (DeepLense). Specifically, it aims to classify simulated lensing images into three categories based on the type of dark matter substructure:
1. `no` - No substructure
2. `sphere` - Spherical substructure
3. `vort` - Vortex substructure

The input data consists of `.npy` arrays with dimensions `(1, 150, 150)`. Two distinct approaches were implemented and evaluated.

## Models Availability

**Note:** The models are available on a Google Drive link: [Google Drive](https://drive.google.com/drive/folders/1xzt1aNQmNBNNbml3uO_ENXXd87nr1Ew0?usp=sharing)

## Directory Structure

* **`MultiClassClassfication/`**: Contains the standard Convolutional Neural Network (CNN) approach based on a ResNet architecture. 
  * `MultiClassClassification_notebook.ipynb`: A comprehensive notebook outlining the dataset preparation, standard ResNet architecture, training process, and evaluation.
  * Achieved high classification performance (~93.5% accuracy, ~0.99 AUC).
* **`FourierNeuralOperators/`**: Contains an alternative approach utilizing a Fourier Neural Operator (FNO) to perform spectral convolutions in the frequency domain.
  * `FourierNeuralOperators_notebook.ipynb`: A complete pipeline substituting standard spatial convolutions with Fourier-domain mappings.
  * Demonstrated significantly poorer performance (~35.6% accuracy, close to random guessing for 3 classes) and much higher computational overhead compared to the ResNet approach.
* **`requirement.txt`**: Contains the necessary Python packages and dependencies for the project.

## Models Comparison 

A direct comparison reveals that the spatial feature extraction of the standard ResNet is far superior to the global frequency mapping of the FNO architecture for this specific task:
* **Accuracy:** ResNet (93.5%) vs. FNO (35.6%)
* **Training Time:** The ResNet model completed training in ~3.7 hours, whereas the FNO model suffered from excessive computational overhead, taking ~64.5 hours and still failing to converge meaningfully.

## Requirements and Installation

Install the required packages using:
```bash
pip install -r requirement.txt
```

## References
* Alexander, Stephon, et al. "Deep learning the morphology of dark matter substructure." *The Astrophysical Journal* 893.1 (2020): 15.
* Varma, Sreedevi, Malcolm Fairbairn, and Julio Figueroa. "Dark matter subhalos, strong lensing and machine learning." *arXiv preprint arXiv:2005.05353* (2020).
* Johnny, Williamson, et al. "Fourier neural operator for image classification." *2022 17th Iberian Conference on Information Systems and Technologies (CISTI)*. IEEE, 2022.
* Li, Zongyi, et al. "Fourier neural operator for parametric partial differential equations." *arXiv preprint arXiv:2010.08895* (2020).
* Kashefi, Ali, and Tapan Mukerji. "A novel Fourier neural operator framework for classification of multi-sized images: Application to three dimensional digital porous media." *Physics of Fluids* 36.5 (2024).