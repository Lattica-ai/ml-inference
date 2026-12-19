import torch
import prismanet5

# The CIFAR-10 normalization that the network was trained with: (x - mean) / std per color
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


def test_model(model, test_loader, device):
    model.eval()  # Set model to evaluation mode
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    accuracy = 100 * correct / total if total > 0 else 0.0
    print(f'Accuracy on test data: {accuracy:.2f}%')
    return accuracy


def predict(pixels_file, predictions_file='predictions.txt'):
    """
    Run PrismaNet5 on pixel data from a file and save its predictions.

    Each line in `pixels_file` should contain 3072 float values (3*32*32), space-separated.
    """
    model = prismanet5.load_model()

    pixel_data = []
    with open(pixels_file, 'r') as f:
        for line in f:
            vals = [float(x) for x in line.strip().split() if x]
            if len(vals) != 3 * 32 * 32:
                raise ValueError(f"Each line must contain exactly 3072 pixel values, got {len(vals)}")
            pixel_data.append(vals)

    if not pixel_data:
        return []

    images = torch.tensor(pixel_data, dtype=torch.float64).reshape(-1, 3, 32, 32)
    mean = torch.tensor(MEAN, dtype=torch.float64)[:, None, None]
    std = torch.tensor(STD, dtype=torch.float64)[:, None, None]

    with torch.no_grad():
        predictions = model((images - mean) / std).argmax(dim=1).tolist()

    with open(predictions_file, 'w') as out:
        for p in predictions:
            out.write(f"{p}\n")

    return predictions
