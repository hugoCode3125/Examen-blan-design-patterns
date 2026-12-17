package ma.enset.nn.observer;

import ma.enset.nn.core.NeuralNetwork;

/**
 * Observateur notifié à chaque changement d'état du réseau de neurones.
 */
public interface NetworkObserver {

    void onStateChanged(NeuralNetwork network, String previousState, String newState);
}
