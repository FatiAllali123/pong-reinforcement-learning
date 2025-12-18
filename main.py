import pygame
import matplotlib.pyplot as plt
import numpy as np
from game import PongGame
from agent import QLearningAgent, QLearningAgent2

def plot_agent_reward(rewards, window_size=100, save_path='rewards_plot.png'):
    """
    Dessine le graphe des récompenses de l'agent au fil du temps
    
    Paramètres:
    - rewards: Liste des récompenses par épisode
    - window_size: Taille de la fenêtre pour la moyenne mobile
    - save_path: Chemin pour sauvegarder le graphe
    """
    plt.figure(figsize=(12, 6))
    
    # Graphe des récompenses brutes
    plt.subplot(1, 2, 1)
    plt.plot(rewards, alpha=0.3, label='Récompenses par épisode')
    
    # Calculer la moyenne mobile
    if len(rewards) >= window_size:
        moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        plt.plot(range(window_size-1, len(rewards)), moving_avg, 
                label=f'Moyenne mobile ({window_size} épisodes)', linewidth=2)
    
    plt.xlabel('Épisode')
    plt.ylabel('Récompense totale')
    plt.title('Récompenses de l\'agent au fil du temps')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Graphe cumulatif
    plt.subplot(1, 2, 2)
    cumulative_rewards = np.cumsum(rewards)
    plt.plot(cumulative_rewards, color='green')
    plt.xlabel('Épisode')
    plt.ylabel('Récompense cumulative')
    plt.title('Récompenses cumulatives')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n📊 Graphe sauvegardé dans: {save_path}")
    plt.show()


def train_rl_vs_ai(episodes=1000, render_every=100):
    """
    Mode 1: Entraînement Agent RL vs IA simple
    
    L'agent RL (gauche) apprend à jouer contre une IA simple (droite)
    qui suit simplement la balle
    
    Paramètres:
    - episodes: Nombre de parties d'entraînement
    - render_every: Afficher le jeu tous les N épisodes
    """
    print("\n" + "="*60)
    print("🎮 MODE 1: AGENT RL vs IA SIMPLE")
    print("="*60)
    
    # Créer le jeu et l'agent
    game = PongGame(mode="RL_vs_AI")
    agent = QLearningAgent(
        n_bins=10,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.9995,
        epsilon_min=0.01
    )
    
    print(f"\n🚀 Début de l'entraînement pour {episodes} épisodes...")
    print("💡 L'agent va apprendre progressivement à jouer!\n")
    
    for episode in range(episodes):
        # Réinitialiser le jeu
        state = game.reset()
        discrete_state = game.discretize_state(state, agent.n_bins)
        done = False
        episode_reward = 0
        
        # Afficher le jeu tous les render_every épisodes
        game.render_game = (episode % render_every == 0)
        
        # Boucle de jeu
        while not done:
            # Gérer les événements Pygame
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    game.close()
                    return agent
            
            # L'agent choisit une action
            action = agent.get_action(discrete_state, training=True)
            
            # Exécuter l'action dans le jeu
            next_state, reward, done, info = game.step(action)
            next_discrete_state = game.discretize_state(next_state, agent.n_bins)
            
            # L'agent apprend de cette expérience
            agent.update_q_value(discrete_state, action, reward, next_discrete_state)
            agent.add_reward(reward)
            
            # Passer à l'état suivant
            discrete_state = next_discrete_state
            episode_reward += reward
            
            # Afficher le jeu si nécessaire
            if game.render_game:
                game.render()
        
        # Fin de l'épisode
        agent.end_episode()
        
        # Afficher les progrès tous les 50 épisodes
        if (episode + 1) % 50 == 0:
            stats = agent.get_statistics()
            print(f"Épisode {episode + 1}/{episodes} | "
                  f"Récompense moyenne: {stats['average_reward']:.2f} | "
                  f"Epsilon: {stats['epsilon']:.4f} | "
                  f"États appris: {stats['q_table_size']}")
    
    print("\n✅ Entraînement terminé!")
    
    # Sauvegarder l'agent
    agent.save('agent_rl_vs_ai.pkl')
    
    # Afficher les statistiques finales
    stats = agent.get_statistics()
    print("\n📊 STATISTIQUES FINALES:")
    print(f"  - Total d'épisodes: {stats['total_episodes']}")
    print(f"  - Récompense moyenne (100 derniers): {stats['average_reward']:.2f}")
    print(f"  - États appris: {stats['q_table_size']}")
    print(f"  - Epsilon final: {stats['epsilon']:.4f}")
    
    # Dessiner le graphe des récompenses
    plot_agent_reward(agent.total_rewards, save_path='rewards_rl_vs_ai.png')
    
    game.close()
    return agent


def train_rl_vs_human(episodes=100):
    """
    Mode 2: Agent RL vs Joueur Humain
    
    L'agent RL (gauche) apprend en jouant contre vous!
    Contrôles: Flèches HAUT/BAS
    
    Paramètres:
    - episodes: Nombre de parties d'entraînement
    """
    print("\n" + "="*60)
    print("🎮 MODE 2: AGENT RL vs JOUEUR HUMAIN")
    print("="*60)
    print("\n🎯 CONTRÔLES:")
    print("  - Flèche HAUT: Monter")
    print("  - Flèche BAS: Descendre")
    print("  - ESC: Quitter\n")
    
    # Créer le jeu et l'agent
    game = PongGame(mode="RL_vs_Human")
    game.render_game = True
    
    # Charger l'agent pré-entraîné ou en créer un nouveau
    agent = QLearningAgent(n_bins=10, learning_rate=0.1, discount_factor=0.95)
    agent.load('agent_rl_vs_ai.pkl')  # Essayer de charger un agent existant
    
    print(f"🚀 Début du jeu pour {episodes} parties...")
    print("💪 Battez l'agent RL!\n")
    
    for episode in range(episodes):
        state = game.reset()
        discrete_state = game.discretize_state(state, agent.n_bins)
        done = False
        human_action = 0  # 0 = rester, 1 = monter, 2 = descendre
        
        print(f"\n--- Partie {episode + 1}/{episodes} ---")
        
        while not done:
            # Gérer les événements (contrôles humains)
            human_action = 0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    game.close()
                    return agent
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        game.close()
                        return agent
            
            # Vérifier les touches pressées
            keys = pygame.key.get_pressed()
            if keys[pygame.K_UP]:
                human_action = 1
            elif keys[pygame.K_DOWN]:
                human_action = 2
            
            # L'agent RL choisit une action
            agent_action = agent.get_action(discrete_state, training=True)
            
            # Exécuter les actions
            next_state, reward, done, info = game.step(agent_action, human_action)
            next_discrete_state = game.discretize_state(next_state, agent.n_bins)
            
            # L'agent apprend
            agent.update_q_value(discrete_state, agent_action, reward, next_discrete_state)
            agent.add_reward(reward)
            
            discrete_state = next_discrete_state
            
            # Afficher le jeu
            game.render()
        
        # Fin de partie
        agent.end_episode()
        print(f"Score - Vous: {game.opponent_score} | Agent RL: {game.player_score}")
    
    # Sauvegarder et afficher les résultats
    agent.save('agent_rl_vs_human.pkl')
    plot_agent_reward(agent.total_rewards, save_path='rewards_rl_vs_human.png')
    
    game.close()
    return agent


def train_rl_vs_rl(episodes=1000, render_every=100):
    """
    Mode 3: Agent RL vs Agent RL
    
    Deux agents RL apprennent en jouant l'un contre l'autre!
    
    Paramètres:
    - episodes: Nombre de parties d'entraînement
    - render_every: Afficher le jeu tous les N épisodes
    """
    print("\n" + "="*60)
    print("🎮 MODE 3: AGENT RL vs AGENT RL")
    print("="*60)
    
    # Créer le jeu et les deux agents
    game = PongGame(mode="RL_vs_RL")
    
    agent1 = QLearningAgent(
        n_bins=10,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.9995
    )
    
    agent2 = QLearningAgent2(
        n_bins=10,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.9995
    )
    
    print(f"\n🚀 Début de l'entraînement pour {episodes} épisodes...")
    print("🤖 Deux agents RL apprennent ensemble!\n")
    
    for episode in range(episodes):
        state = game.reset()
        discrete_state = game.discretize_state(state, agent1.n_bins)
        done = False
        
        game.render_game = (episode % render_every == 0)
        
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    game.close()
                    return agent1, agent2
            
            # Les deux agents choisissent une action
            action1 = agent1.get_action(discrete_state, training=True)
            action2 = agent2.get_action(discrete_state, training=True)
            
            # Exécuter les actions
            next_state, reward, done, info = game.step(action1, action2)
            next_discrete_state = game.discretize_state(next_state, agent1.n_bins)
            
            # Les deux agents apprennent
            agent1.update_q_value(discrete_state, action1, reward, next_discrete_state)
            agent1.add_reward(reward)
            
            # L'agent 2 reçoit la récompense inverse (son point de vue)
            agent2.update_q_value(discrete_state, action2, -reward, next_discrete_state)
            agent2.add_reward(-reward)
            
            discrete_state = next_discrete_state
            
            if game.render_game:
                game.render()
        
        # Fin d'épisode pour les deux agents
        agent1.end_episode()
        agent2.end_episode()
        
        if (episode + 1) % 50 == 0:
            stats1 = agent1.get_statistics()
            stats2 = agent2.get_statistics()
            print(f"Épisode {episode + 1}/{episodes} | "
                  f"Agent1 Récompense: {stats1['average_reward']:.2f} | "
                  f"Agent2 Récompense: {stats2['average_reward']:.2f}")
    
    print("\n✅ Entraînement terminé!")
    
    # Sauvegarder les agents
    agent1.save('agent1_rl_vs_rl.pkl')
    agent2.save('agent2_rl_vs_rl.pkl')
    
    # Afficher les graphes
    plot_agent_reward(agent1.total_rewards, save_path='rewards_agent1_rl_vs_rl.png')
    plot_agent_reward(agent2.total_rewards, save_path='rewards_agent2_rl_vs_rl.png')
    
    game.close()
    return agent1, agent2


def demo_trained_agent(agent_file='agent_rl_vs_ai.pkl', episodes=10):
    """
    Démo: Regarder un agent entraîné jouer
    
    Paramètres:
    - agent_file: Fichier de l'agent à charger
    - episodes: Nombre de parties à jouer
    """
    print("\n" + "="*60)
    print("👀 MODE DÉMONSTRATION")
    print("="*60)
    
    game = PongGame(mode="RL_vs_AI")
    game.render_game = True
    
    agent = QLearningAgent()
    if not agent.load(agent_file):
        print("❌ Aucun agent entraîné trouvé. Entraînez d'abord un agent!")
        return
    
    # Mode exploitation uniquement (pas d'exploration)
    agent.epsilon = 0
    
    print(f"\n🎬 L'agent joue {episodes} parties en mode exploitation...")
    
    wins = 0
    losses = 0
    
    for episode in range(episodes):
        state = game.reset()
        discrete_state = game.discretize_state(state, agent.n_bins)
        done = False
        
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    game.close()
                    return
            
            action = agent.get_action(discrete_state, training=False)
            next_state, reward, done, info = game.step(action)
            next_discrete_state = game.discretize_state(next_state, agent.n_bins)
            
            discrete_state = next_discrete_state
            game.render()
        
        if game.player_score > game.opponent_score:
            wins += 1
        else:
            losses += 1
        
        print(f"Partie {episode + 1}: Agent {game.player_score} - {game.opponent_score} IA")
    
    print(f"\n📊 Résultats: {wins} victoires, {losses} défaites")
    print(f"Taux de victoire: {wins/episodes*100:.1f}%")
    
    game.close()


def main_menu():
    """
    Menu principal pour choisir le mode
    """
    print("\n" + "="*60)
    print("🎮 PONG - APPRENTISSAGE PAR RENFORCEMENT (Q-LEARNING)")
    print("="*60)
    print("\nChoisissez un mode:\n")
    print("1. 🤖 Entraîner Agent RL vs IA Simple (Recommandé pour commencer)")
    print("2. 👤 Entraîner Agent RL vs Humain (Jouez contre l'agent!)")
    print("3. 🤖🤖 Entraîner Agent RL vs Agent RL (Deux agents apprennent)")
    print("4. 👀 Démo - Regarder un agent entraîné jouer")
    print("5. ❌ Quitter")
    
    choice = input("\nVotre choix (1-5): ").strip()
    
    if choice == "1":
        episodes = input("\nNombre d'épisodes d'entraînement (défaut: 1000): ").strip()
        episodes = int(episodes) if episodes else 1000
        agent = train_rl_vs_ai(episodes=episodes)
        
        # Proposer une démo
        demo = input("\nVoulez-vous voir l'agent jouer? (o/n): ").strip().lower()
        if demo == 'o':
            demo_trained_agent('agent_rl_vs_ai.pkl', episodes=5)
    
    elif choice == "2":
        episodes = input("\nNombre de parties à jouer (défaut: 100): ").strip()
        episodes = int(episodes) if episodes else 100
        train_rl_vs_human(episodes=episodes)
    
    elif choice == "3":
        episodes = input("\nNombre d'épisodes d'entraînement (défaut: 1000): ").strip()
        episodes = int(episodes) if episodes else 1000
        train_rl_vs_rl(episodes=episodes)
    
    elif choice == "4":
        print("\nAgents disponibles:")
        print("  1. agent_rl_vs_ai.pkl")
        print("  2. agent_rl_vs_human.pkl")
        print("  3. agent1_rl_vs_rl.pkl")
        
        agent_choice = input("Quel agent voulez-vous voir? (1-3): ").strip()
        agent_files = {
            '1': 'agent_rl_vs_ai.pkl',
            '2': 'agent_rl_vs_human.pkl',
            '3': 'agent1_rl_vs_rl.pkl'
        }
        
        if agent_choice in agent_files:
            demo_trained_agent(agent_files[agent_choice], episodes=10)
    
    elif choice == "5":
        print("\n👋 Au revoir!")
        return
    
    else:
        print("\n❌ Choix invalide!")
    
    # Proposer de recommencer
    again = input("\nVoulez-vous faire autre chose? (o/n): ").strip().lower()
    if again == 'o':
        main_menu()


if __name__ == "__main__":
    try:
        main_menu()
    except KeyboardInterrupt:
        print("\n\n⚠️  Programme interrompu par l'utilisateur")
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        import traceback
        traceback.print_exc()