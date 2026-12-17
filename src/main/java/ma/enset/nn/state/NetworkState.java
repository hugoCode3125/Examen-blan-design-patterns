package ma.enset.nn.state;

import ma.enset.nn.core.NeuralNetwork;
import ma.enset.nn.core.TrainingSample;

import java.util.List;

/**
 * État du réseau : encapsule les opérations autorisées et les transitions.
 */
public interface NetworkState {

    String name();

    void fit(NeuralNetwork network);

    void train(NeuralNetwork network, List<TrainingSample> samples, int epochs, double learningRate);

    double[] predict(NeuralNetwork network, double[] input);
}
