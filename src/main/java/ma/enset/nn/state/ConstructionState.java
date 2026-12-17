package ma.enset.nn.state;

import ma.enset.nn.core.NeuralNetwork;
import ma.enset.nn.core.TrainingSample;

import java.util.List;

/**
 * État initial : le réseau est construit mais pas encore entraîné.
 * fit() initialise les connexions et passe à Training.
 */
public class ConstructionState implements NetworkState {

    @Override
    public String name() {
        return "Construction";
    }

    @Override
    public void fit(NeuralNetwork network) {
        network.initializeConnections();
        network.changeState(new TrainingState());
    }

    @Override
    public void train(NeuralNetwork network, List<TrainingSample> samples, int epochs, double learningRate) {
        fit(network);
        network.getState().train(network, samples, epochs, learningRate);
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        throw new IllegalStateException(
                "Prédiction impossible en état Construction : le réseau n'est pas entraîné");
    }
}
