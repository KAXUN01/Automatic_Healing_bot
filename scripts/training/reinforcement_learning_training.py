"""
Reinforcement Learning Training Script for Google Colab
This script trains RL agents for autonomous server healing and recovery actions.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gym
from gym import spaces
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')

class ServerEnvironment(gym.Env):
    """
    Custom Gym environment for server health management
    """
    
    def __init__(self, max_steps=1000):
        super(ServerEnvironment, self).__init__()
        
        # Action space: 0=no_action, 1=restart_service, 2=scale_up, 3=scale_down, 
        # 4=clear_cache, 5=restart_server, 6=load_balance
        self.action_space = spaces.Discrete(7)
        
        # State space: [cpu, memory, disk, network_in, network_out, response_time, 
        # connections, error_rate, load_avg, temperature, health_score]
        self.observation_space = spaces.Box(
            low=0, high=100, shape=(11,), dtype=np.float32
        )
        
        self.max_steps = max_steps
        self.current_step = 0
        self.state = None
        self.health_threshold = 70.0
        
    def reset(self):
        """Reset environment to initial state"""
        self.current_step = 0
        # Initialize with random server state
        self.state = np.random.uniform(20, 80, 11).astype(np.float32)
        self.state[-1] = self._calculate_health_score()  # Health score
        return self.state
    
    def step(self, action):
        """Execute action and return new state, reward, done, info"""
        self.current_step += 1
        
        # Apply action effects
        reward = self._apply_action(action)
        
        # Update server state (simulate natural changes)
        self._update_server_state()
        
        # Calculate health score
        health_score = self._calculate_health_score()
        self.state[-1] = health_score
        
        # Check if episode is done
        done = (self.current_step >= self.max_steps) or (health_score < 20)
        
        # Additional reward based on health improvement
        reward += self._calculate_health_reward(health_score)
        
        info = {
            'health_score': health_score,
            'action_taken': action,
            'step': self.current_step
        }
        
        return self.state, reward, done, info
    
    def _apply_action(self, action):
        """Apply action and return immediate reward"""
        reward = 0
        
        if action == 0:  # No action
            reward = 0
        elif action == 1:  # Restart service
            # Improves response time and error rate
            self.state[5] *= 0.8  # Reduce response time
            self.state[7] *= 0.5  # Reduce error rate
            reward = 10
        elif action == 2:  # Scale up
            # Reduces CPU and memory usage
            self.state[0] *= 0.7  # Reduce CPU
            self.state[1] *= 0.7  # Reduce memory
            reward = 15
        elif action == 3:  # Scale down
            # Saves resources but might increase load
            self.state[0] *= 1.1  # Slight CPU increase
            self.state[1] *= 1.1  # Slight memory increase
            reward = 5
        elif action == 4:  # Clear cache
            # Improves response time
            self.state[5] *= 0.6  # Reduce response time
            reward = 8
        elif action == 5:  # Restart server
            # Resets most metrics but takes time
            self.state[0] = 20  # Reset CPU
            self.state[1] = 30  # Reset memory
            self.state[5] = 100  # Reset response time
            self.state[7] = 0.01  # Reset error rate
            reward = 20
        elif action == 6:  # Load balance
            # Distributes load
            self.state[0] *= 0.8  # Reduce CPU
            self.state[1] *= 0.8  # Reduce memory
            self.state[5] *= 0.9  # Slight response time improvement
            reward = 12
        
        return reward
    
    def _update_server_state(self):
        """Simulate natural server state changes"""
        # Add some random variation to simulate real server behavior
        noise = np.random.normal(0, 2, 10)
        self.state[:10] += noise
        
        # Keep values within bounds
        self.state[:10] = np.clip(self.state[:10], 0, 100)
    
    def _calculate_health_score(self):
        """Calculate overall server health score"""
        cpu, memory, disk, _, _, response_time, connections, error_rate, load_avg, temperature = self.state[:10]
        
        # Weighted health calculation
        cpu_score = max(0, 100 - cpu)
        memory_score = max(0, 100 - memory)
        disk_score = max(0, 100 - disk)
        response_score = max(0, 100 - (response_time / 50))  # Normalize response time
        connection_score = max(0, 100 - (connections / 5))  # Normalize connections
        error_score = max(0, 100 - (error_rate * 1000))  # Normalize error rate
        load_score = max(0, 100 - (load_avg * 20))  # Normalize load
        temp_score = max(0, 100 - abs(temperature - 50) * 2)  # Optimal temp around 50°C
        
        # Weighted average
        health_score = (
            cpu_score * 0.2 + memory_score * 0.2 + disk_score * 0.1 +
            response_score * 0.15 + connection_score * 0.1 + 
            error_score * 0.15 + load_score * 0.05 + temp_score * 0.05
        )
        
        return max(0, min(100, health_score))
    
    def _calculate_health_reward(self, health_score):
        """Calculate reward based on health score"""
        if health_score > 80:
            return 5
        elif health_score > 60:
            return 2
        elif health_score > 40:
            return -2
        else:
            return -10

class DQNAgent:
    """
    Deep Q-Network agent for server healing
    """
    
    def __init__(self, state_size, action_size, learning_rate=0.001, 
                 gamma=0.95, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Neural network
        self.q_network = self._build_network()
        self.target_network = self._build_network()
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Experience replay
        self.memory = deque(maxlen=10000)
        self.batch_size = 32
        
    def _build_network(self):
        """Build the neural network"""
        return nn.Sequential(
            nn.Linear(self.state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, self.action_size)
        )
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay buffer"""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state):
        """Choose action using epsilon-greedy policy"""
        if np.random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        q_values = self.q_network(state_tensor)
        return np.argmax(q_values.cpu().data.numpy())
    
    def replay(self):
        """Train the network on a batch of experiences"""
        if len(self.memory) < self.batch_size:
            return
        
        batch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor([e[0] for e in batch])
        actions = torch.LongTensor([e[1] for e in batch])
        rewards = torch.FloatTensor([e[2] for e in batch])
        next_states = torch.FloatTensor([e[3] for e in batch])
        dones = torch.BoolTensor([e[4] for e in batch])
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def update_target_network(self):
        """Update target network with current network weights"""
        self.target_network.load_state_dict(self.q_network.state_dict())

class RLTrainer:
    """
    Reinforcement Learning trainer for server healing
    """
    
    def __init__(self, episodes=1000, max_steps=1000):
        self.episodes = episodes
        self.max_steps = max_steps
        self.env = ServerEnvironment(max_steps)
        self.agent = DQNAgent(
            state_size=11,
            action_size=7,
            learning_rate=0.001,
            gamma=0.95,
            epsilon=1.0,
            epsilon_decay=0.995,
            epsilon_min=0.01
        )
        
        self.scores = []
        self.avg_scores = []
        self.episode_rewards = []
        
    def train(self):
        """Train the RL agent"""
        print("🤖 Starting Reinforcement Learning Training")
        print("="*60)
        
        for episode in range(self.episodes):
            state = self.env.reset()
            total_reward = 0
            health_scores = []
            
            for step in range(self.max_steps):
                action = self.agent.act(state)
                next_state, reward, done, info = self.env.step(action)
                
                self.agent.remember(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
                health_scores.append(info['health_score'])
                
                if done:
                    break
                
                if len(self.agent.memory) > self.agent.batch_size:
                    self.agent.replay()
            
            # Update target network every 10 episodes
            if episode % 10 == 0:
                self.agent.update_target_network()
            
            self.scores.append(total_reward)
            self.episode_rewards.append(total_reward)
            
            # Calculate average score
            if len(self.scores) >= 100:
                avg_score = np.mean(self.scores[-100:])
                self.avg_scores.append(avg_score)
            else:
                self.avg_scores.append(np.mean(self.scores))
            
            # Print progress
            if episode % 100 == 0:
                avg_health = np.mean(health_scores) if health_scores else 0
                print(f"Episode {episode}, Score: {total_reward:.2f}, "
                      f"Avg Score: {self.avg_scores[-1]:.2f}, "
                      f"Epsilon: {self.agent.epsilon:.3f}, "
                      f"Avg Health: {avg_health:.2f}")
        
        print("\n✅ Training completed!")
        return self.scores, self.avg_scores
    
    def plot_training_progress(self):
        """Plot training progress"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot scores
        ax1.plot(self.scores, alpha=0.3, label='Episode Scores')
        ax1.plot(self.avg_scores, label='Average Score (100 episodes)')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Score')
        ax1.set_title('Training Progress')
        ax1.legend()
        ax1.grid(True)
        
        # Plot epsilon decay
        episodes = range(len(self.scores))
        epsilon_values = [self.agent.epsilon_min + (1.0 - self.agent.epsilon_min) * 
                         (self.agent.epsilon_decay ** ep) for ep in episodes]
        ax2.plot(episodes, epsilon_values)
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Epsilon')
        ax2.set_title('Epsilon Decay')
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def evaluate_agent(self, num_episodes=10):
        """Evaluate the trained agent"""
        print(f"\n🔍 Evaluating agent over {num_episodes} episodes...")
        
        evaluation_scores = []
        health_improvements = []
        action_usage = {i: 0 for i in range(7)}
        
        for episode in range(num_episodes):
            state = self.env.reset()
            total_reward = 0
            initial_health = state[-1]
            health_scores = [initial_health]
            
            for step in range(self.max_steps):
                # Use greedy policy (no exploration)
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                q_values = self.agent.q_network(state_tensor)
                action = np.argmax(q_values.cpu().data.numpy())
                
                next_state, reward, done, info = self.env.step(action)
                state = next_state
                total_reward += reward
                health_scores.append(info['health_score'])
                action_usage[action] += 1
                
                if done:
                    break
            
            final_health = health_scores[-1]
            health_improvement = final_health - initial_health
            
            evaluation_scores.append(total_reward)
            health_improvements.append(health_improvement)
            
            print(f"Episode {episode + 1}: Score={total_reward:.2f}, "
                  f"Health Improvement={health_improvement:.2f}")
        
        # Print evaluation results
        print(f"\n📊 Evaluation Results:")
        print(f"Average Score: {np.mean(evaluation_scores):.2f} ± {np.std(evaluation_scores):.2f}")
        print(f"Average Health Improvement: {np.mean(health_improvements):.2f} ± {np.std(health_improvements):.2f}")
        
        print(f"\n🎯 Action Usage:")
        action_names = ['No Action', 'Restart Service', 'Scale Up', 'Scale Down', 
                       'Clear Cache', 'Restart Server', 'Load Balance']
        for i, (action, count) in enumerate(action_usage.items()):
            percentage = (count / sum(action_usage.values())) * 100
            print(f"{action_names[i]}: {count} times ({percentage:.1f}%)")
        
        return evaluation_scores, health_improvements, action_usage
    
    def save_model(self, save_path='./models/'):
        """Save the trained model"""
        import os
        os.makedirs(save_path, exist_ok=True)
        
        torch.save({
            'q_network_state_dict': self.agent.q_network.state_dict(),
            'target_network_state_dict': self.agent.target_network.state_dict(),
            'optimizer_state_dict': self.agent.optimizer.state_dict(),
            'epsilon': self.agent.epsilon,
            'scores': self.scores,
            'avg_scores': self.avg_scores
        }, f"{save_path}rl_agent_model.pth")
        
        print(f"RL model saved to {save_path}")

def main():
    """
    Main training function for Google Colab
    """
    print("🚀 Starting Reinforcement Learning Training for Server Healing")
    print("="*70)
    
    # Initialize trainer
    trainer = RLTrainer(episodes=1000, max_steps=1000)
    
    # Train the agent
    scores, avg_scores = trainer.train()
    
    # Plot training progress
    trainer.plot_training_progress()
    
    # Evaluate the trained agent
    evaluation_scores, health_improvements, action_usage = trainer.evaluate_agent(num_episodes=20)
    
    # Save the model
    trainer.save_model()
    
    print("\n✅ RL Training completed successfully!")
    print("The agent is ready for autonomous server healing!")

if __name__ == "__main__":
    main()
