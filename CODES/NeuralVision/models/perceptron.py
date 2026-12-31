import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from utils.evaluation import confusion_matrix, classification_metrics,plot_confusion_matrix,classification_report,plot_training_history
from utils.dataset import train_loader, validation_loader, test_loader

def prepare_binary_dataset(loader,class_a=0,class_b=1):
    if class_a == class_b:
        raise ValueError("Classes must be different")

    if not (0 <= class_a <= 9 and 0 <= class_b <= 9):
        raise ValueError("Classes must be between 0 and 9")
    X_batches=[]
    y_batches=[]
    for images,labels in loader:
        
        mask=(labels==class_a) | (labels==class_b)
        
        images=images[mask]
        labels=labels[mask]
        
        if len(labels)==0:
            continue
        
        images=images.reshape(-1,784)
        labels= (labels==class_b).long()
        
        images=images.numpy()
        labels=labels.numpy()
        X_batches.append(images)
        y_batches.append(labels)
        
    if not X_batches:
        raise ValueError("No matching samples found")
        
    X=np.concatenate(X_batches,axis=0)
    y=np.concatenate(y_batches,axis=0)
    
    return X,y

def prepare_multiclass_dataset(loader):
    
    X_batches=[]
    y_batches=[]
    
    for images,labels in loader:
        images=images.reshape(-1,784)
        
        images=images.numpy()
        labels=labels.numpy()
        
        X_batches.append(images)
        y_batches.append(labels)
        
    if not X_batches:
        raise ValueError("No samples found")
    
    X=np.concatenate(X_batches,axis=0)
    y=np.concatenate(y_batches,axis=0)
    
    return X,y


        
        
class Perceptron:
    def __init__(self,input_size=784,learning_rate=0.01):
        
        rng = np.random.default_rng(42)
        self.weights = rng.standard_normal(input_size)
        self.bias=0.0
        self.learning_rate=learning_rate

    def step(self,z):
        return np.where(z>=0,1,0)
    
    def forward(self,X):
        
        z=np.dot(X,self.weights)+self.bias
        
        return z
    
    def predict(self,X):
        
        z=self.forward(X)
        
        predictions=self.step(z)
        
        return predictions
    
    
    def update(self, X, y):

        predictions = self.predict(X)
        e= y - predictions
        self.weights+=self.learning_rate*np.dot(X.T,e)
        self.bias+=self.learning_rate*np.sum(e)
     
        return e
 
    def accuracy(self, X, y):
        
        predictions=self.predict(X)
        accuracy = np.mean(predictions == y)
        return accuracy
 
    def fit(self, X, y, epochs=10):

        history = {
        "accuracy": [],
        "errors": []
        }

        for epoch in range(epochs):

            errors = 0

            for xi, yi in zip(X, y):

            # Update model parameters
              e=self.update(xi,yi)
              errors+= abs(e)
              
            training_accuracy = self.accuracy(X, y)
            history["accuracy"].append(training_accuracy)
            history["errors"].append(errors)
            
            print(f"Epoch {epoch + 1}/{epochs} - Accuracy: {training_accuracy:.4f}, Errors: {errors}")
            
              
        return history
    
    
class MultiClassPerceptron:
    def __init__(self,input_size=784,num_classes=10,learning_rate=0.01,initialization:str="zeros",random_state:int=42):
        rng = np.random.default_rng(random_state)
        if initialization=="zeros":
            self.weights=np.zeros((input_size,num_classes))
        elif initialization=="random":
            self.weights=rng.normal(loc=0.0,scale=0.01,size=(input_size,num_classes))
            
        else:
            raise ValueError("Invalid initialization method. Choose 'zeros' or 'random'.")
        self.bias=np.zeros(num_classes)
        self.learning_rate=learning_rate
        
    
    def forward(self,X):
        z=np.dot(X,self.weights)+self.bias
        return z
        
    def predict(self,X):
        z=self.forward(X)
        predictions=np.argmax(z,axis=-1)
        return predictions
    
    def update(self,X,y):
        z=self.forward(X)
        predictions=np.argmax(z,axis=-1)
        
        if predictions==y:
            return 0
        
        self.weights[:,y]+=self.learning_rate*X
        self.bias[y]+=self.learning_rate
        
        self.weights[:,predictions]-=self.learning_rate*X
        self.bias[predictions]-=self.learning_rate
        
        return 1
    
    def accuracy(self,X,y):
        predictions=self.predict(X)
        accuracy=np.mean(predictions==y)
        return accuracy
    
    def fit(self,X,y,epochs=10,shuffle:bool=True,random_state:int=42):
        
        rng=np.random.default_rng(random_state)
        
   
        history={
            "accuracy":[],
            "errors":[]
        }
        
        for epoch in range(epochs):

            errors = 0

            # Generate sample indices for the current epoch
            if shuffle:
                indices = rng.permutation(len(X))
            else:
                indices = np.arange(len(X))

            # Train using the generated sample order
            for idx in indices:

                x_i = X[idx]
                y_i = y[idx]

                errors += self.update(x_i, y_i)

            training_accuracy = self.accuracy(X, y)

            history["accuracy"].append(training_accuracy)
            history["errors"].append(errors)

            print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"Accuracy: {training_accuracy:.4f}, "
            f"Errors: {errors}"
        )

        return history
    
    def save(self,file_path:str|Path):
        """
        Saves the model's weights and bias to a specified file path.

        Args:
            file_path (str | Path): The path where the model will be saved.
        """
        
        file_path = Path(file_path)
        if file_path.suffix != ".npz":
            file_path = file_path.with_suffix(".npz")
        
        file_path.parent.mkdir(parents=True, exist_ok=True)
        input_size,num_classes=self.weights.shape
        
        np.savez(file_path, weights=self.weights, bias=self.bias, input_size=input_size, num_classes=num_classes,learning_rate=self.learning_rate)
        
        print(f"Model saved to {file_path}")
        
    @classmethod
    def load(cls, file_path: str | Path) -> "MultiClassPerceptron":
        """
        Loads the model's weights and bias from a specified file path.

        Args:
            file_path (str | Path): The path from where the model will be loaded."""
            
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"No such file: '{file_path}'")
        
        
        with np.load(file_path, allow_pickle=False) as data:
            weights = data["weights"]
            bias = data["bias"]
            input_size = int(data["input_size"])
            num_classes = int(data["num_classes"])
            learning_rate = float(data["learning_rate"])
            
        if weights.shape != (input_size, num_classes):
            raise ValueError(
                f"Loaded weights shape {weights.shape} does not match expected shape ({input_size}, {num_classes})"
            )
            
        if bias.shape != (num_classes,):
            raise ValueError(
                f"Loaded bias shape {bias.shape} does not match expected shape ({num_classes},)"
            )

        model = cls(
            input_size=input_size,
            num_classes=num_classes,
            learning_rate=learning_rate
        )
        model.weights = weights
        model.bias = bias

        return model

              
  
     

    
    
if __name__ == "__main__":
    from experiments.perceptron.experiments import get_best_experiment

    results_path = Path(__file__).resolve().parent.parent / "results" / "all_experiment_results.csv"
    if not results_path.exists():
        raise FileNotFoundError(
            f"Experiment results not found at '{results_path}'. Run experiments.py first."
        )

    with results_path.open("r", encoding="utf-8") as f:
        all_results = [
            {
                "learning_rate": float(row["learning_rate"]),
                "epochs": int(row["epochs"]),
                "shuffle": row["shuffle"].strip().lower() == "true",
                "initialization": row["initialization"],
                "random_state": int(row["random_state"]),
                "train_accuracy": float(row["train_accuracy"]),
                "val_accuracy": float(row["val_accuracy"]),
                "training_time": float(row["training_time"]),
            }
            for row in csv.DictReader(f)
        ]

    X_train, y_train = prepare_multiclass_dataset(train_loader)
    best_config = get_best_experiment(all_results)

    model = MultiClassPerceptron(
    input_size=X_train.shape[1],
    num_classes=10,
    learning_rate=best_config["learning_rate"],
    initialization=best_config["initialization"],
    random_state=best_config["random_state"]
)

    model.fit(
    X_train,
    y_train,
    epochs=best_config["epochs"],
    shuffle=best_config["shuffle"],
    random_state=best_config["random_state"]
)

    model.save("checkpoints/perceptron.npz")
    
    
    
    
    
