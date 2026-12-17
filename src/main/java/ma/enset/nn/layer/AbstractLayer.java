package ma.enset.nn.layer;

import ma.enset.nn.activation.ActivationFunction;
import ma.enset.nn.core.Neuron;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Squelette commun aux couches : stockage des neurones, sortie courante et activation.
 */
public abstract class AbstractLayer implements Layer {

    protected final String name;
    protected final List<Neuron> neurons;
    protected double[] lastOutput;

    protected AbstractLayer(String name, List<Neuron> neurons) {
        this.name = name;
        this.neurons = new ArrayList<>(neurons);
        this.lastOutput = new double[neurons.size()];
    }

    @Override
    public String name() {
        return name;
    }

    @Override
    public List<Neuron> neurons() {
        return Collections.unmodifiableList(neurons);
    }

    @Override
    public double[] lastOutput() {
        return lastOutput == null ? new double[0] : lastOutput.clone();
    }

    /**
     * Applique la fonction d'activation de chaque neurone aux sommes pondérées.
     * Si tous les neurones partagent une fonction vectorielle (Softmax), elle est appliquée au vecteur.
     */
    protected double[] applyActivation(double[] rawSums) {
        double[] outputs = new double[rawSums.length];
        if (neurons.isEmpty()) {
            lastOutput = outputs;
            return outputs;
        }

        ActivationFunction first = neurons.get(0).getActivationFunction();
        boolean homogeneousVectorWise = first.isVectorWise();
        if (homogeneousVectorWise) {
            for (Neuron neuron : neurons) {
                if (neuron.getActivationFunction() != first) {
                    homogeneousVectorWise = false;
                    break;
                }
            }
        }

        if (homogeneousVectorWise) {
            outputs = first.applyVector(rawSums);
            for (int i = 0; i < neurons.size(); i++) {
                neurons.get(i).setOutput(outputs[i]);
            }
        } else {
            for (int i = 0; i < neurons.size(); i++) {
                ActivationFunction activation = neurons.get(i).getActivationFunction();
                outputs[i] = activation.apply(rawSums[i]);
                neurons.get(i).setOutput(outputs[i]);
            }
        }

        lastOutput = outputs.clone();
        return outputs;
    }
}
