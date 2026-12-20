import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import os
import sys
from absl import app, flags

# Add the current directory to the Python path
sys.path.insert(0, os.path.dirname(__file__))

import model as square_mlp
import test

FLAGS = flags.FLAGS

# 1. Configuration
BATCH_SIZE = 64
RNG_SEED = 42 # for reproducibility
DATA_DIR='./harness/mnist/data'

# Define command line flags safely to allow importing this module from other apps
try:
    flags.DEFINE_integer('batch_size', BATCH_SIZE, 'Batch size for evaluation')
    flags.DEFINE_string('data_dir', './harness/mnist/data', 'Directory to store/load MNIST dataset')
    flags.DEFINE_integer('seed', RNG_SEED, 'Random seed for reproducibility')

    flags.DEFINE_boolean('export_test_data', False, 'Export test dataset to file and exit')
    flags.DEFINE_string('test_data_output', 'mnist_test.txt', 'Output file for exported test data')
    flags.DEFINE_integer('num_samples', -1, 'Number of samples to export (-1 for all samples)')

    flags.DEFINE_boolean('predict', False, 'Run prediction on pixels file and exit')
    flags.DEFINE_string('pixels_file', '', 'Path to file containing pixel data for prediction')
    flags.DEFINE_string('predictions_file', 'predictions.txt', 'Output file for predictions')
except flags.DuplicateFlagError:
    pass

# Ensure reproducibility
torch.manual_seed(RNG_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RNG_SEED)

# 2. Data Loading and Preprocessing
def get_mnist_transform():
    """
    Get the standard MNIST transform for preprocessing.
    
    Returns:
        transforms.Compose: Transform pipeline for MNIST data
    """
    return transforms.Compose([
        transforms.ToTensor(), # Converts PIL Image or numpy.ndarray to FloatTensor and scales to [0.0, 1.0]
        transforms.Normalize((0.1307,), (0.3081,)) # Normalize with MNIST dataset's mean and std
    ])

def load_and_preprocess_data(batch_size=BATCH_SIZE, data_dir=DATA_DIR):
    """
    Load and preprocess MNIST dataset.
    
    Args:
        batch_size (int): Batch size for data loaders
        data_dir (str): Directory to store/load dataset
    
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    transform = get_mnist_transform()

    # Download MNIST dataset
    full_dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

    # Split training data into training and validation sets
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader
    

# 3. Model Definition: See model.py, which loads SquareMLP with its trained weights


# 5. Testing Function: See test.py


# Function to export test data to separate files.
def export_test_pixels_labels(data_dir=DATA_DIR, pixels_file="mnist_pixels.txt", labels_file="mnist_labels.txt", num_samples=-1, seed=None):
    """
    Export MNIST test dataset to separate label and pixel files using random sampling.
    
    Args:
        data_dir (str): Directory to download dataset temporarily.
        pixels_file (str): Path to the output file for pixel values
        labels_file (str): Path to the output file for labels
        num_samples (int): Number of samples to export (-1 for all)
    """
    if seed is not None:
        torch.manual_seed(seed)

    # Get the total number of samples in the test dataset
    transform = transforms.Compose([
        transforms.ToTensor(),  # Converts PIL Image or numpy.ndarray to FloatTensor and scales to [0.0, 1.0]
    ])
    test_dataset = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    total_samples = len(test_dataset)

    # Determine how many samples to export
    samples_to_export = total_samples if num_samples == -1 else min(num_samples, total_samples)

    # Use sample_test_data to get random samples (but without normalization for export)
    if samples_to_export == total_samples:
        
        with open(labels_file, 'w') as label_f, open(pixels_file, 'w') as pixel_f:
            for image, label in test_dataset:
                # Flatten the image to 784 dimensions (28x28)
                flattened_image = image.view(-1).numpy()
                
                # Write label to labels file
                label_f.write(f"{label}\n")
                
                # Write pixel values to pixels file
                pixel_values = " ".join(f"{pixel:.6f}" for pixel in flattened_image)
                pixel_f.write(f"{pixel_values}\n")
    else:
        
        # Generate random indices
        random_indices = torch.randperm(total_samples)[:samples_to_export]
        
        # Create a subset dataset using the random indices
        subset_dataset = torch.utils.data.Subset(test_dataset, random_indices)
        
        # Create DataLoader for the subset
        subset_loader = DataLoader(subset_dataset, batch_size=1, shuffle=False)
        
        with open(labels_file, 'w') as label_f, open(pixels_file, 'w') as pixel_f:
            for batch_images, batch_labels in subset_loader:
                for image, label in zip(batch_images, batch_labels):
                    # Flatten the image to 784 dimensions (28x28)
                    flattened_image = image.view(-1).numpy()
                    
                    # Write label to labels file
                    label_f.write(f"{label.item()}\n")
                    
                    # Write pixel values to pixels file
                    pixel_values = " ".join(f"{pixel:.6f}" for pixel in flattened_image)
                    pixel_f.write(f"{pixel_values}\n")


def export_test_data(data_dir=DATA_DIR, output_file='mnist_test.txt', num_samples=-1, seed=None):
    """
    Export MNIST test dataset to separate label and pixel files using random sampling.
    
    Args:
        data_dir (str): Directory to load dataset from
        output_file (str): Base output file path (will create .labels and .pixels files)
        num_samples (int): Number of samples to export (-1 for all)
    """
    # Create separate file names for labels and pixels
    base_name = str(output_file).rsplit('.', 1)[0] if '.' in str(output_file) else str(output_file)
    labels_file = f"{base_name}_labels.txt"
    pixels_file = f"{base_name}_pixels.txt"
    export_test_pixels_labels(data_dir=data_dir, pixels_file=pixels_file, labels_file=labels_file, num_samples=num_samples, seed=seed)


def run_predict(model_path, pixels_file, predictions_file, device="cpu"):
    """
    Run SquareMLP on the given pixel file and write its predictions. SquareMLP comes with its trained weights
    (model.WEIGHTS) and runs on the CPU: model_path, the reference MLP's weights that cleartext_impl.py names, and
    device are not used.
    """
    test.predict(pixels_file, predictions_file)



def main(argv):
    # Check if we should just export test data and exit
    if FLAGS.export_test_data:
        print("Export mode: Loading and exporting test data...")
        export_test_data(data_dir=FLAGS.data_dir, output_file=FLAGS.test_data_output, num_samples=FLAGS.num_samples)
        print("Export completed. Exiting.")
        return
    
    # Set random seed for reproducibility
    torch.manual_seed(FLAGS.seed)

    # Check if we should run prediction and exit
    if FLAGS.predict:
        if not FLAGS.pixels_file:
            print("Error: pixels_file must be specified when using --predict flag")
            return
        print("Prediction mode: Running inference on provided pixel data...")
        run_predict(square_mlp.WEIGHTS, FLAGS.pixels_file, FLAGS.predictions_file)
        print("Prediction completed. Exiting.")
        return
    else:
        # Testing the model
        _, _, test_loader = load_and_preprocess_data(batch_size=FLAGS.batch_size, data_dir=FLAGS.data_dir)
        print(f"\nEvaluating model on test data...")
        test.test_model(square_mlp.load_model(), test_loader, "cpu")


if __name__ == '__main__':
    app.run(main)
