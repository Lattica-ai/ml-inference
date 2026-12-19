
import torch
import model as square_mlp

# The MNIST normalization that the network was trained with: (x - mean) / std
MEAN, STD = 0.1307, 0.3081

def test_model(model, test_loader, device):
    model.eval() # Set model to evaluation mode
    correct = 0
    total = 0
    with torch.no_grad(): # Disable gradient calculation
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    accuracy = 100 * correct / total
    print(f'Accuracy on test data: {accuracy:.2f}%')
    return accuracy


def predict(pixels_file, predictions_file='predictions.txt'):
    """
    Run SquareMLP on pixel data from a file and save its predictions.
    
    Args:
        pixels_file (str): Path to file containing pixel data (one sample per line, 784 values per line)
        predictions_file (str): Path to save the predictions
    
    Returns:
        list: List of predicted class labels
    """
    model = square_mlp.load_model()
    
    # Read pixel data from file
    pixel_data = []
    with open(pixels_file, 'r') as f:
        for line in f:
            # Parse the line and convert to float values
            pixel_values = [float(x) for x in line.strip().split()]
            if len(pixel_values) != 784:
                raise ValueError(f"Each line must contain exactly 784 pixel values, got {len(pixel_values)}")
            pixel_data.append(pixel_values)
    
    # The pixels are in [0, 1]: apply the MNIST normalization
    pixel_tensor = (torch.tensor(pixel_data, dtype=torch.float64) - MEAN) / STD

    # Make predictions
    with torch.no_grad():
        predictions = model(pixel_tensor).argmax(dim=1).tolist()
    
    # Save predictions to file
    with open(predictions_file, 'w') as f:
        for pred in predictions:
            f.write(f"{pred}\n")
    
    return predictions
