Breast Cancer Ultrasound Image Classifier
End-to-End Deep Learning Model with AWS Lambda Deployment

📌 Project Overview

Breast cancer diagnosis relies heavily on medical imaging, where subtle visual patterns can significantly influence clinical decisions. Ultrasound imaging is widely adopted due to its safety, affordability, and accessibility; however, image quality variability and noise make consistent interpretation challenging.

This project implements an end-to-end deep learning pipeline to automatically classify breast ultrasound images into three diagnostic categories:
Normal
Benign
Malignant
A Convolutional Neural Network (CNN) using ResNet50 transfer learning is trained to learn discriminative features directly from ultrasound images. The trained model is exported to TensorFlow Lite (TFLite) and deployed as a containerized inference service on AWS Lambda, exposed via a public Lambda Function URL for scalable, on-demand predictions.

📌Project Details

The Breast Ultrasound Images Dataset consists of ultrasound scans accompanied by segmentation mask images. These masks—binary or multi-class—identify regions of interest within the ultrasound images (such as tumor boundaries) and are primarily intended for segmentation tasks, where the goal is to delineate anatomical structures in unseen data. In some cases, segmentation masks can also support image classification by guiding models to focus on clinically relevant regions.

During exploratory data analysis (EDA), I observed that several ultrasound images were associated with multiple segmentation masks. Selecting the most appropriate mask in such cases requires specialized clinical expertise, introducing ambiguity into the training process. Additionally, analysis of class-wise average images revealed a high degree of intra-class variability, indicating substantial heterogeneity within each diagnostic category and suggesting that distinguishing features between classes may be subtle and difficult to capture.

Given these considerations, I chose to exclude segmentation masks and train a pure image-based classification model, with the objective of evaluating how effectively deep learning models can learn discriminative features from raw ultrasound images alone across normal, benign, and malignant classes.

The dataset exhibits a mild class imbalance, with benign samples being more prevalent than malignant and normal cases (approximately 50% / 25% / 20%). This imbalance can bias model predictions toward the majority class. Initial experiments using a CNN trained from scratch showed that data augmentation techniques (random rotation, flipping, and zooming) did not improve performance and, in fact, reduced classification accuracy compared to training on the original dataset. This suggests that augmentation may introduce distortions that hinder the learning of generalizable features and potentially exacerbate the effects of class imbalance. As a result, subsequent training was conducted without augmentation.

To improve performance, I implemented transfer learning using the convolutional layers of the ResNet50 architecture as a feature extractor and applied class weighting to mitigate class imbalance. In the first training phase, the ResNet50 base was frozen and only the newly added fully connected layers were trained, with careful tuning of hyperparameters such as layer depth, neuron count, dropout rate, and learning rate. In a second phase, the outermost convolutional layers of ResNet50 were unfrozen and fine-tuned on the training data. This fine-tuning step led to improved validation accuracy, albeit with some increase in overfitting.

The final fine-tuned model achieved approximately 85% accuracy on the test dataset. Precision and recall metrics indicate strong performance in distinguishing normal versus abnormal breast tissue, while differentiation between benign and malignant cases remains more challenging, with a tendency toward benign predictions—likely influenced by the underlying class imbalance.

Overall, these results demonstrate the ability of convolutional neural networks to learn meaningful and discriminative features from highly heterogeneous medical images without relying on segmentation masks, highlighting their potential for automated diagnostic support in ultrasound-based breast cancer screening.

The final solution supports:
Local inference via Docker
Cloud inference via AWS Lambda (container image)
Reproducible deployment using Amazon ECR

🗂️ Project Structure

breast\_cancer\_classifier\_submit/

├── README.md

├── requirements.txt              # Local development dependencies

├── requirements-docker.txt       # Lightweight inference dependencies

├── train.py                      # Model training pipeline

├── lambda\_function.py            # AWS Lambda handler (lazy-loaded model)

├── test.py                       # Local \& cloud inference client

├── Dockerfile

├── .dockerignore

├── models/

│   ├── breast\_cancer\_classifier.tflite

│   └── labels.json

└── data/

&nbsp;   └── full/                     # Dataset (ultrasound images only)


📂 Dataset

Breast Ultrasound Images Dataset (Kaggle)

🔗 https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset/

Dataset Details
Ultrasound images and segmentation masks
Three diagnostic classes: Normal, Benign, Malignant

Reference
Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. (2020).
Dataset of breast ultrasound images.
Data in Brief, 28:104863
⚠️ Note

Only ultrasound images were used for classification. Mask images were excluded after exploratory analysis due to ambiguity and inconsistent availability.

🛠️ Technologies Used

Language: Python 3.12
Deep Learning: TensorFlow, Keras, TensorFlow Lite
Model Architecture: ResNet50 (Transfer Learning)
Image Processing: NumPy, Pillow
Environment: venv (Windows)
Containerization: Docker, Docker Buildx (linux/amd64)
Cloud Deployment: AWS Lambda (Container Image), Amazon ECR
Version Control: Git \& GitHub

🔄 End-to-End Workflow
Dataset preparation (ultrasound images only)
Exploratory Data Analysis (EDA)
Image preprocessing and normalization
Train/validation/test split
Transfer learning with ResNet50
Model fine-tuning and evaluation
Model export to .tflite
Dockerized inference pipeline
Local container inference
Cloud deployment using AWS Lambda Function URL

▶️ How to Reproduce

1️⃣ Environment Setup (Windows)

python -m venv .venv

.\\.venv\\Scripts\\Activate

pip install -r requirements.txt

2️⃣ Dataset Preparation
Download the dataset from Kaggle and place it under:
data/full/
Remove segmentation masks (ultrasound images only):

if \[ ! -d "./data/us\_only" ]; then

&nbsp; cp -r ./data/full ./data/us\_only

&nbsp; rm -rf ./data/us\_only/\*/mask

fi

🧠 Training Pipeline

Training logic is implemented in train.py.
python train.py
Or specify paths explicitly:
python train.py -i ./data/us\_only -o ./models/breast\_cancer\_classifier.tflite
Training Steps
Image loading \& preprocessing
Frozen ResNet50 feature extraction
Dense layer training
Selective fine-tuning
Model evaluation
Export to .keras and .tflite
⚠️ A fixed random seed is not enforced; results may vary slightly between runs.
🔍 Inference Pipeline

Local Docker Inference

Build the image:

docker build -t breast-cancer-classifier .

Run locally (Lambda runtime emulation):
docker run --rm -it -p 9000:8080 breast-cancer-classifier

Test:
python test.py --path "path\\to\\image.png" --endpoint http://localhost:9000/2015-03-31/functions/function/invocations
☁️ Cloud Deployment (AWS Lambda)
Key Design Decisions
TensorFlow Lite used instead of full TensorFlow to reduce cold-start time
Model and labels are lazy-loaded inside Lambda to avoid init timeouts
Docker image built for linux/amd64 compatibility
Public Lambda Function URL used 

Deployment Steps Summary
Create ECR repository
Build and push container image:
docker buildx build --platform linux/amd64 --load -t breast-cancer-classifier:amd64 .

docker tag breast-cancer-classifier:amd64 <ECR\_URI>:v1-amd64

docker push <ECR\_URI>:v1-amd64

Create Lambda function from image
Configure memory (2048 MB) and timeout (60–90s)
Enable Lambda Function URL (public access)
 "FunctionUrl": "https://4g4hd77zc5oxk5b2l337mmyijy0smbcf.lambda-url.us-east-1.on.aws/",

Cloud Inference Test

python test.py `

&nbsp; --path "data\\full\\benign\\benign (1).png" `

&nbsp; --endpoint "https://<lambda-function-url>.lambda-url.us-east-1.on.aws/"



📊 Results \& Insights
Test Accuracy: ~85%
Strong separation between normal vs abnormal
Benign vs malignant remains challenging due to class overlap
Lazy-loading significantly reduced Lambda cold-start failures
TFLite inference enabled stable serverless deployment

🚀 Future Improvements
Targeted augmentation for minority classes
Seeded training for full reproducibility
Attention-guided models using segmentation masks
Model quantization for faster inference
CI/CD pipeline for automated deployments

