package ma.enset.nn.state;

import ma.enset.nn.core.NeuralNetwork;
import ma.enset.nn.core.TrainingSample;

import java.util.List;

/**
 * État d'entraînement : train() exécute l'apprentissage puis passe à Trained.
 */
public class TrainingState implements NetworkState {

    @Override
    public String name() {
        return "Training";
    }

    @Override
    public void fit(NeuralNetwork network) {
        network.initializeConnections();
    }

    @Override
    public void train(NeuralNetwork network, List<TrainingSample> samples, int epochs, double learningRate) {
        network.trainInternal(samples, epochs, learningRate);
        network.changeState(new TrainedState());
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        throw new IllegalStateException(
                "Prédiction impossible en état Training : l'entraînement n'est pas terminé");
    }
}
