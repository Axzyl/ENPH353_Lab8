import random
import pickle
import os


class QLearn:
    def __init__(self, actions, epsilon, alpha, gamma):
        self.q = {}
        self.epsilon = epsilon  # exploration constant
        self.alpha = alpha      # learning rate
        self.gamma = gamma      # discount factor
        self.actions = actions
        self.best_reward = -9999

        # Try loading existing best policy
        self.loadQ("best_policy")

    def loadQ(self, filename):
        '''
        Load the Q state-action values from a pickle file.
        '''

        script_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(script_dir, "policies", filename + ".pickle")

        if os.path.exists(filepath):
            with open(filepath, "rb") as f:
                self.q = pickle.load(f)
            print("Loaded file:", filepath)
        else:
            print("No saved policy found, starting fresh.")

    def saveQ(self, filename):
        '''
        Save the Q state-action values in a pickle file.
        '''

        script_dir = os.path.dirname(os.path.abspath(__file__))

        save_dir = os.path.join(script_dir, "policies")
        os.makedirs(save_dir, exist_ok=True)

        filepath = os.path.join(save_dir, filename + ".pickle")

        with open(filepath, "wb") as f:
            pickle.dump(self.q, f)

        print("Wrote to file:", filepath)

    def getQ(self, state, action):
        '''
        returns the state-action Q value or 0.0 if missing
        '''
        return self.q.get((state, action), 0.0)

    def chooseAction(self, state, return_q=False):
        '''
        returns a random action epsilon % of the time or the action 
        associated with the largest Q value in (1-epsilon)% of the time
        '''

        # Get Q-values for all actions
        q = [self.getQ(state, a) for a in self.actions]

        # Exploration
        if random.random() < self.epsilon:
            action = random.choice(self.actions)

        # Exploitation
        else:
            max_q = max(q)

            # Find all best actions (tie handling)
            best_indices = [i for i, val in enumerate(q) if val == max_q]

            chosen_index = random.choice(best_indices)
            action = self.actions[chosen_index]

        if return_q:
            return action, q

        return action

    def learn(self, state1, action1, reward, state2):
        '''
        updates the Q(state,action) dictionary using the Bellman update
        '''

        # Current Q value
        q1 = self.q.get((state1, action1), 0.0)

        # Best Q for next state
        q2_values = [self.q.get((state2, a), 0.0) for a in self.actions]
        max_q2 = max(q2_values)

        # Bellman update
        new_q = q1 + self.alpha * (reward + self.gamma * max_q2 - q1)

        # Store updated value
        self.q[(state1, action1)] = new_q

    def save_best_Q(self, reward, filename):
        '''
        Save Q-table if this episode has the best reward so far
        '''

        if reward > self.best_reward:
            self.best_reward = reward
            self.saveQ(filename)
            print("New best reward:", reward)



