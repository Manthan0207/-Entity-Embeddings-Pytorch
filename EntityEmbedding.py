import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE


#dummy dataset
num_restaurants = 10
num_areas = 5
n_samples = 200


torch.manual_seed(42)
#it will take random 200 nums from 0 to 9 
#i've used this to make the fake orders data
restaurants_ids = torch.randint(0 , 10 , (n_samples ,))
areas_id = torch.randint(0 , num_areas , (n_samples ,))

#it will take float num from 0 to 1 and then mul with 10 
#it will return a tensor of size 200 
distances = torch.rand(n_samples , 1) * 10;

delivery_time = (
    restaurants_ids.float() * 0.5 +
    areas_id.float() * 1.0 +
    distances.view(-1) * 2.0 +
    torch.randn(n_samples) * 0.5
)

class DeliveryTimeModel(nn.Module) :
    def __init__(self, num_restaurants, num_areas , emb_dim = 4) :
        super().__init__()
        # Instead of restaurant ID "3" being just the number 3
        # Embedding converts it to a 4-dimensional vector like [0.2, -0.5, 0.8, 0.1]
        self.rest_emb = nn.Embedding(num_restaurants , emb_dim) # Convert restaurant IDs (0-9) and area IDs (0-4) into meaningful 4-dimensional vectors
        self.area_emb = nn.Embedding(num_areas , emb_dim)
        self.fc1 = nn.Linear(emb_dim*2 + 1 , 16) ## 9 inputs → 16 hidden neurons
        self.fc2 = nn.Linear(16 , 1) # 16 hidden → 1 output

    def forward(self , rest_id , area_id , distance) :
        rest_vec = self.rest_emb(rest_id) # Convert restaurant ID to vector
        area_vec = self.area_emb(area_id) # Convert area ID to vector
        #it concatenates the vectors
        x = torch.cat([rest_vec , area_vec , distance] , dim=1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

model = DeliveryTimeModel(num_restaurants , num_areas , emb_dim=4)
optimizer = optim.Adam(model.parameters() , lr = 0.01)
loss_fn = nn.MSELoss()

       
for epoch in range(200) :
    optimizer.zero_grad() #reset gradients and makes it 0
    preds = model(restaurants_ids , areas_id , distances)
    loss = loss_fn(preds.view(-1) , delivery_time) #compare predictions and actual delivery time
    loss.backward() #calculate to adjusting weights
    optimizer.step() #it updates the weight 
    if(epoch % 50 == 0) :
        print(f"Epoch {epoch}  , Loss : {loss.item():.4f}")

print("Restaurants Embedding:\n" , model.rest_emb.weight.data)
print("Area Embedding:\n" , model.area_emb.weight.data)

# =============================================================================
# TESTING NEW DATA
# =============================================================================
print("\n" + "="*50)
print("TESTING NEW DATA")
print("="*50)

model.eval()  # set model to evaluation mode
with torch.no_grad():  # Don't calculate gradients for testing
    
    # test  2: Restaurant 5, Area 2, Distance 8.5
    test_rest_id = torch.tensor([5])
    test_area_id = torch.tensor([2])
    test_distance = torch.tensor([[8.5]])
    
    prediction = model(test_rest_id, test_area_id, test_distance)
    print(f"Test 2 - Restaurant 5, Area 2, Distance 8.5:")
    print(f"Predicted delivery time: {prediction.item():.2f} minutes")
    
    # test  3: Multiple predictions at once
    test_rest_ids = torch.tensor([1, 3, 7])
    test_area_ids = torch.tensor([1, 3, 0])
    test_distances = torch.tensor([[3.0], [7.2], [4.8]])
    
    predictions = model(test_rest_ids, test_area_ids, test_distances)
    print(f"\nTest 3 - Multiple predictions:")
    for i, pred in enumerate(predictions):
        print(f"  Restaurant {test_rest_ids[i]}, Area {test_area_ids[i]}, Distance {test_distances[i].item():.1f}: {pred.item():.2f} minutes")



# Get embeddings
rest_embeddings = model.rest_emb.weight.data.numpy()
area_embeddings = model.area_emb.weight.data.numpy()

# Create subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

ax1.scatter(rest_embeddings[:, 0], rest_embeddings[:, 1], c='red', s=100, alpha=0.7)
for i, (x, y) in enumerate(rest_embeddings[:, :2]):
    ax1.annotate(f'R{i}', (x, y), xytext=(5, 5), textcoords='offset points')
ax1.set_title('Restaurant Embeddings (Dimensions 0 & 1)')
ax1.set_xlabel('Dimension 0')
ax1.set_ylabel('Dimension 1')
ax1.grid(True, alpha=0.3)

ax2.scatter(area_embeddings[:, 0], area_embeddings[:, 1], c='blue', s=100, alpha=0.7)
for i, (x, y) in enumerate(area_embeddings[:, :2]):
    ax2.annotate(f'A{i}', (x, y), xytext=(5, 5), textcoords='offset points')
ax2.set_title('Area Embeddings (Dimensions 0 & 1)')
ax2.set_xlabel('Dimension 0')
ax2.set_ylabel('Dimension 1')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

