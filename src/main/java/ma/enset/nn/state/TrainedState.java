package ma.enset.nn.state;

import ma.enset.nn.core.NeuralNetwork;
import ma.enset.nn.core.TrainingSample;

import java.util.List;

/**
 * État entraîné : predict() est autorisé. fit() réinitialise le réseau pour un nouvel entraînement.
 */
public class TrainedState implements NetworkState {

    @Override
    public String name() {
        return "Trained";
    }

    @Override
    public void fit(NeuralNetwork network) {
        network.initializeConnections();
        network.changeState(new TrainingState());
    }

    @Override
    public void train(NeuralNetwork network, List<TrainingSample> samples, int epochs, double learningRate) {
        throw new IllegalStateException(
                "Le réseau est déjà entraîné ; appeler fit() pour lancer un nouvel entraînement");
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        return network.forward(input);
    }
}
