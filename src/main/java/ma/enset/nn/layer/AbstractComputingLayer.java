package ma.enset.nn.layer;

import ma.enset.nn.core.Neuron;

import java.util.List;

/**
 * Couche qui calcule ses sorties à partir des connexions entrantes de ses neurones.
 */
public abstract class AbstractComputingLayer extends AbstractLayer {

    protected AbstractComputingLayer(String name, List<Neuron> neurons) {
        super(name, neurons);
    }

    @Override
    public double[] forward(double[] input) {
        double[] rawSums = new double[neurons.size()];
        for (int i = 0; i < neurons.size(); i++) {
            rawSums[i] = neurons.get(i).computeRawSum();
        }
        return applyActivation(rawSums);
    }
}
