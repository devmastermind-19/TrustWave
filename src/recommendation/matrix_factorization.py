"""
Matrix Factorization via Stochastic Gradient Descent (SGD).

Decomposes the user-item rating matrix R ≈ P * Q^T + biases.

Prediction: r_hat(u,i) = mu + b_u + b_i + p_u · q_i

Objective (regularized):
    min sum_{(u,i,r)} (r - r_hat(u,i))^2 + lambda * (||p_u||^2 + ||q_i||^2 + b_u^2 + b_i^2)

SGD updates for each observed (u, i, r):
    e_ui = r - r_hat(u,i)
    p_u <- p_u + lr * (e_ui * q_i - lambda * p_u)
    q_i <- q_i + lr * (e_ui * p_u - lambda * q_i)
    b_u <- b_u + lr * (e_ui - lambda * b_u)
    b_i <- b_i + lr * (e_ui - lambda * b_i)
"""
import numpy as np
import time


class MatrixFactorizationSGD:
    """
    Matrix Factorization with SGD for rating prediction.
    
    Learns latent factor vectors for users and items, plus bias terms.
    """
    
    def __init__(self, n_factors: int = 20, learning_rate: float = 0.005,
                 regularization: float = 0.02, n_epochs: int = 30,
                 min_improvement: float = 0.0001, init_std: float = 0.1,
                 seed: int = 42):
        self.n_factors = n_factors
        self.lr = learning_rate
        self.reg = regularization
        self.n_epochs = n_epochs
        self.min_improvement = min_improvement
        self.init_std = init_std
        self.seed = seed
        self.name = f"MF(k={n_factors}, lr={learning_rate}, reg={regularization})"
        
        # Model parameters (initialized in fit)
        self.P = None  # User factors [n_users x n_factors]
        self.Q = None  # Item factors [n_items x n_factors]
        self.b_u = None  # User biases [n_users]
        self.b_i = None  # Item biases [n_items]
        self.mu = None  # Global mean
        self.n_users = 0
        self.n_items = 0
        self.training_history = []
    
    def fit(self, train_ratings: dict, n_users: int, n_items: int,
            val_ratings: dict = None):
        """
        Train the MF model using SGD.
        
        Args:
            train_ratings: {user_id: {item_id: rating}}
            n_users: Total number of users
            n_items: Total number of items
            val_ratings: Optional validation ratings for early stopping
        """
        self.n_users = n_users
        self.n_items = n_items
        
        # Initialize parameters with small random values
        rng = np.random.RandomState(self.seed)
        self.P = rng.normal(0, self.init_std, (n_users, self.n_factors))
        self.Q = rng.normal(0, self.init_std, (n_items, self.n_factors))
        self.b_u = np.zeros(n_users)
        self.b_i = np.zeros(n_items)
        
        # Compute global mean from training data
        all_ratings = []
        train_samples = []
        for uid, items in train_ratings.items():
            for iid, r in items.items():
                if uid < n_users and iid < n_items:
                    train_samples.append((uid, iid, r))
                    all_ratings.append(r)
        
        self.mu = np.mean(all_ratings)
        
        print(f"[{self.name}] Training on {len(train_samples):,} ratings, "
              f"mu={self.mu:.4f}")
        
        # SGD Training Loop
        self.training_history = []
        best_val_rmse = float('inf')
        patience = 3
        patience_counter = 0
        
        for epoch in range(self.n_epochs):
            start_time = time.time()
            rng.shuffle(train_samples)
            
            total_error = 0.0
            for u, i, r in train_samples:
                # Prediction
                pred = self.mu + self.b_u[u] + self.b_i[i] + np.dot(self.P[u], self.Q[i])
                error = r - pred
                total_error += error ** 2
                
                # SGD updates
                self.b_u[u] += self.lr * (error - self.reg * self.b_u[u])
                self.b_i[i] += self.lr * (error - self.reg * self.b_i[i])
                
                p_u_old = self.P[u].copy()
                self.P[u] += self.lr * (error * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (error * p_u_old - self.reg * self.Q[i])
            
            train_rmse = np.sqrt(total_error / len(train_samples))
            epoch_time = time.time() - start_time
            
            record = {'epoch': epoch + 1, 'train_rmse': train_rmse, 'time': epoch_time}
            
            # Validation
            if val_ratings:
                val_rmse = self._compute_rmse(val_ratings)
                record['val_rmse'] = val_rmse
                
                if epoch % 5 == 0 or epoch == self.n_epochs - 1:
                    print(f"  Epoch {epoch+1}/{self.n_epochs}: "
                          f"train_RMSE={train_rmse:.4f}, val_RMSE={val_rmse:.4f}, "
                          f"time={epoch_time:.1f}s")
                
                # Early stopping
                if val_rmse < best_val_rmse - self.min_improvement:
                    best_val_rmse = val_rmse
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"  Early stopping at epoch {epoch+1}, "
                              f"best val RMSE = {best_val_rmse:.4f}")
                        self.training_history.append(record)
                        break
            else:
                if epoch % 5 == 0 or epoch == self.n_epochs - 1:
                    print(f"  Epoch {epoch+1}/{self.n_epochs}: "
                          f"train_RMSE={train_rmse:.4f}, time={epoch_time:.1f}s")
            
            self.training_history.append(record)
        
        print(f"[{self.name}] Training complete. Final train RMSE: {train_rmse:.4f}")
    
    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predict rating for a user-item pair.
        
        Falls back to global mean + available bias for unknown users/items.
        """
        pred = self.mu
        
        if 0 <= user_id < self.n_users:
            pred += self.b_u[user_id]
        if 0 <= item_id < self.n_items:
            pred += self.b_i[item_id]
        if 0 <= user_id < self.n_users and 0 <= item_id < self.n_items:
            pred += np.dot(self.P[user_id], self.Q[item_id])
        
        return float(np.clip(pred, 1.0, 5.0))
    
    def _compute_rmse(self, ratings: dict) -> float:
        """Compute RMSE on a set of ratings."""
        errors = []
        for uid, items in ratings.items():
            for iid, r in items.items():
                pred = self.predict(uid, iid)
                errors.append((r - pred) ** 2)
        return np.sqrt(np.mean(errors)) if errors else float('inf')
