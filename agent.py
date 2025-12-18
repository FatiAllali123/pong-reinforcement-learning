import numpy as np
import random
import pickle

class QLearningAgent:
    """
    Agent qui utilise l'algorithme Q-Learning pour apprendre à jouer au PONG
    
    Q-Learning est un algorithme d'apprentissage par renforcement qui apprend
    à prendre les meilleures actions dans différentes situations.
    """
    
    def __init__(self, n_bins=10, learning_rate=0.1, discount_factor=0.95, 
                 epsilon=1.0, epsilon_decay=0.9995, epsilon_min=0.01):
        """
        Initialise l'agent Q-Learning
        
        Paramètres:
        - n_bins: Nombre de divisions pour discrétiser l'espace d'état
        - learning_rate (alpha): Vitesse d'apprentissage (0 à 1)
        - discount_factor (gamma): Importance des récompenses futures (0 à 1)
        - epsilon: Probabilité d'exploration au début (1 = 100% exploration)
        - epsilon_decay: Taux de diminution de l'exploration
        - epsilon_min: Probabilité minimale d'exploration
        """
        self.n_bins = n_bins
        self.learning_rate = learning_rate  # alpha
        self.discount_factor = discount_factor  # gamma
        self.epsilon = epsilon  # Pour l'exploration vs exploitation
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Table Q: stocke la valeur de chaque action pour chaque état
        # Q[état][action] = valeur estimée de cette action dans cet état
        self.q_table = {}
        
        # Actions possibles: 0 = rester, 1 = monter, 2 = descendre
        self.actions = [0, 1, 2]
        
        # Statistiques d'apprentissage
        self.total_rewards = []
        self.episode_rewards = 0
    
    def get_q_value(self, state, action):
        """
        Obtient la valeur Q pour un état et une action donnés
        Si l'état n'existe pas encore, l'initialise à 0
        """
        if state not in self.q_table:
            # Initialiser tous les Q-values à 0 pour ce nouvel état
            self.q_table[state] = {a: 0.0 for a in self.actions}
        
        return self.q_table[state][action]
    
    def get_action(self, state, training=True):
        """
        Choisit une action en utilisant la stratégie epsilon-greedy
        
        Epsilon-greedy signifie:
        - Avec probabilité epsilon: choisir une action aléatoire (EXPLORATION)
        - Avec probabilité (1-epsilon): choisir la meilleure action (EXPLOITATION)
        
        Paramètres:
        - state: L'état actuel du jeu
        - training: Si False, utilise toujours la meilleure action (pas d'exploration)
        """
        # Si on n'est pas en mode entraînement, toujours choisir la meilleure action
        if not training:
            return self.greedy_action(state)
        
        # Stratégie epsilon-greedy
        if random.random() < self.epsilon:
            # EXPLORATION: Action aléatoire
            return random.choice(self.actions)
        else:
            # EXPLOITATION: Meilleure action (greedy)
            return self.greedy_action(state)
    
    def greedy_action(self, state):
        """
        Choisit l'action avec la plus haute valeur Q (action gourmande/greedy)
        C'est la "meilleure" action selon ce que l'agent a appris
        """
        # S'assurer que l'état existe dans la table Q
        if state not in self.q_table:
            self.q_table[state] = {a: 0.0 for a in self.actions}
        
        # Trouver l'action avec la valeur Q maximale
        q_values = self.q_table[state]
        max_q = max(q_values.values())
        
        # Si plusieurs actions ont la même valeur max, en choisir une au hasard
        best_actions = [action for action, q in q_values.items() if q == max_q]
        
        return random.choice(best_actions)
    
    def update_q_value(self, state, action, reward, next_state):
        """
        Met à jour la valeur Q en utilisant la formule de Q-Learning
        
        Formule Q-Learning:
        Q(s,a) = Q(s,a) + α * [r + γ * max(Q(s',a')) - Q(s,a)]
        
        Où:
        - Q(s,a): Valeur actuelle de l'action 'a' dans l'état 's'
        - α (alpha): Taux d'apprentissage
        - r: Récompense reçue
        - γ (gamma): Facteur d'actualisation (importance du futur)
        - max(Q(s',a')): Meilleure valeur Q possible dans le prochain état
        """
        # Valeur Q actuelle
        current_q = self.get_q_value(state, action)
        
        # Meilleure valeur Q possible dans le prochain état
        if next_state not in self.q_table:
            self.q_table[next_state] = {a: 0.0 for a in self.actions}
        
        max_next_q = max(self.q_table[next_state].values())
        
        # Calcul de la nouvelle valeur Q
        # C'est ici que l'apprentissage se produit!
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * max_next_q - current_q
        )
        
        # Mettre à jour la table Q
        self.q_table[state][action] = new_q
    
    def update_epsilon(self):
        """
        Diminue epsilon pour réduire progressivement l'exploration
        Au début, l'agent explore beaucoup (essaie des actions aléatoires)
        Avec le temps, il exploite ce qu'il a appris (utilise les meilleures actions)
        """
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def add_reward(self, reward):
        """Ajoute une récompense à l'épisode actuel"""
        self.episode_rewards += reward
    
    def end_episode(self):
        """
        Termine un épisode et enregistre les statistiques
        Un épisode = une partie complète (jusqu'à ce qu'un joueur marque)
        """
        self.total_rewards.append(self.episode_rewards)
        self.episode_rewards = 0
        self.update_epsilon()
    
    def get_statistics(self):
        """
        Retourne les statistiques d'apprentissage
        """
        if len(self.total_rewards) == 0:
            return {
                'total_episodes': 0,
                'average_reward': 0,
                'epsilon': self.epsilon,
                'q_table_size': len(self.q_table)
            }
        
        return {
            'total_episodes': len(self.total_rewards),
            'average_reward': np.mean(self.total_rewards[-100:]),  # Moyenne des 100 derniers
            'total_reward': sum(self.total_rewards),
            'epsilon': self.epsilon,
            'q_table_size': len(self.q_table)
        }
    
    def save(self, filename='q_learning_agent.pkl'):
        """Sauvegarde l'agent (table Q et paramètres)"""
        data = {
            'q_table': self.q_table,
            'epsilon': self.epsilon,
            'total_rewards': self.total_rewards,
            'n_bins': self.n_bins,
            'learning_rate': self.learning_rate,
            'discount_factor': self.discount_factor,
            'epsilon_decay': self.epsilon_decay,
            'epsilon_min': self.epsilon_min
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"Agent sauvegardé dans {filename}")
    
    def load(self, filename='q_learning_agent.pkl'):
        """Charge un agent pré-entraîné"""
        try:
            with open(filename, 'rb') as f:
                data = pickle.load(f)
            
            self.q_table = data['q_table']
            self.epsilon = data['epsilon']
            self.total_rewards = data['total_rewards']
            self.n_bins = data['n_bins']
            self.learning_rate = data['learning_rate']
            self.discount_factor = data['discount_factor']
            self.epsilon_decay = data['epsilon_decay']
            self.epsilon_min = data['epsilon_min']
            
            print(f"Agent chargé depuis {filename}")
            print(f"États appris: {len(self.q_table)}, Épisodes: {len(self.total_rewards)}")
            return True
        except FileNotFoundError:
            print(f"Fichier {filename} non trouvé")
            return False
    
    def reset_episode(self):
        """Réinitialise les récompenses de l'épisode"""
        self.episode_rewards = 0


# Classe pour un deuxième agent RL (mode RL vs RL)
class QLearningAgent2(QLearningAgent):
    """
    Deuxième agent Q-Learning pour le mode RL vs RL
    Hérite de toutes les fonctionnalités de QLearningAgent
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Peut avoir des paramètres différents si nécessaire