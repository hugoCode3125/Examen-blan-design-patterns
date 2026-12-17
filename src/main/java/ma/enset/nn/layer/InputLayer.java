package ma.enset.nn.layer;

import ma.enset.nn.core.Neuron;

import java.util.List;

/**
 * Couche d'entrée : transmet directement le vecteur d'entrée à ses neurones.
 */
public class InputLayer extends AbstractLayer {

    public InputLayer(String name, List<Neuron> neurons) {
        super(name, neurons);
    }

    @Override
    public double[] forward(double[] input) {
        if (input == null || input.length != size()) {
            throw new IllegalArgumentException(
                    "La couche " + name + " attend " + size() + " valeurs en entrée");
        }
        double[] outputs = new double[size()];
        for (int i = 0; i < size(); i++) {
            outputs[i] = input[i];
            neurons.get(i).setOutput(input[i]);
        }
        lastOutput = outputs.clone();
        return outputs;
    }
}
