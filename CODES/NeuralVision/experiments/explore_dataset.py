import matplotlib.pyplot as plt
from utils.dataset import (
    train_dataset,
    test_dataset,
    validation_dataset,
    train_loader,
    validation_loader,
    test_loader
)
import torch


# # Assignment A — Dataset Inspection

# image, label = train_dataset[0]

# print("Total Training Images:", len(train_dataset))
# print("Total Testing Images:", len(test_dataset))
# print("Total Validation Images:", len(validation_dataset))
# print("Image Shape:", image.shape)
# print("Label:", label)
# print("Tensor data type:", image.dtype)
# print("Minimum pixel value:", torch.min(image).item())
# print("Maximum pixel value:", torch.max(image).item())


# # Assignment D — Dataset Splitting Verification

# train_set = set(train_dataset.indices)
# validation_set = set(validation_dataset.indices)

# overlap = train_set.intersection(validation_set)

# assert len(overlap) == 0, "Data leakage detected!"

# print("Overlap between training and validation datasets:", len(overlap))


# # Assignment E — DataLoader Inspection

# batchimage, batchlabel = next(iter(train_loader))

# print("Training Batches:", len(train_loader))
# print("Validation Batches:", len(validation_loader))
# print("Testing Batches:", len(test_loader))
# print("Batch Image Shape:", batchimage.shape)
# print("Batch Label Shape:", batchlabel.shape)


# # Assignment B — Visualize First Image

# plt.imshow(image.squeeze(0), cmap="gray")
# plt.title(f"Label: {label}")
# plt.axis("off")
# plt.show()


# # Assignment C — Visualize Random Dataset Samples

# indices = torch.randperm(len(train_dataset))[:9]

# fig, axes = plt.subplots(3, 3, figsize=(8, 8))
# axes = axes.flatten()

# for i in range(9):
#     image, label = train_dataset[indices[i].item()]

#     axes[i].imshow(image.squeeze(0), cmap="gray")
#     axes[i].set_title(f"Label: {label}")
#     axes[i].axis("off")

# plt.tight_layout()
# plt.show()


# # Assignment E — Visualize Random Images From First Batch

# indices = torch.randperm(batchimage.shape[0])[:9]

# fig, axes = plt.subplots(3, 3, figsize=(8, 8))
# axes = axes.flatten()

# for i in range(9):

#     index = indices[i].item()

#     axes[i].imshow(
#         batchimage[index].squeeze(0),
#         cmap="gray"
#     )

#     axes[i].set_title(
#         f"Label: {batchlabel[index].item()}"
#     )

#     axes[i].axis("off")

# plt.tight_layout()
# plt.show()


# # Assignment E — Inspect Last Training Batch

# last_batch_size = (
#     len(train_dataset) % train_loader.batch_size
#     or train_loader.batch_size
# )

# print("Last Training Batch Size:", last_batch_size)


#Assignment F — Class Distribution

def analyze_distribution(dataset):
    if isinstance(dataset,torch.utils.data.Subset):
        labels=dataset.dataset.targets[dataset.indices]
    else:
        labels=dataset.targets
        
    counts=torch.bincount(labels,minlength=10)
    
    percentage=(counts/len(dataset))*100
    
    for i in range(10):
        print(
            f"Digit {i}: "
            f"Count={counts[i].item()}, "
            f"Percentage={percentage[i].item():.2f}%"
        )
        
    assert counts.sum().item() == len(dataset), "Sample count mismatch!"

    return counts, percentage
        
def plot_distribution(counts, title):

    plt.bar(range(10), counts, color="steelblue")

    plt.xlabel("Digit")
    plt.ylabel("Number of Samples")
    plt.title(title)
    plt.xticks(range(10))

    plt.show() 

print("\nTraining Distribution:")
train_counts, train_percentages = analyze_distribution(train_dataset)
plot_distribution(train_counts, "Training Set")

print("\nValidation Distribution:")
val_counts, val_percentages = analyze_distribution(validation_dataset)
plot_distribution(val_counts, "Validation Set")

print("\nTesting Distribution:")
test_counts, test_percentages = analyze_distribution(test_dataset)
plot_distribution(test_counts, "Testing Set")

