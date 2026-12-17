package ma.enset.nn.layer;

import ma.enset.nn.core.Neuron;

import java.util.List;

/**
 * Couche de sortie : dernière couche du réseau, calcule les sorties finales.
 */
public class OutputLayer extends AbstractComputingLayer {

    public OutputLayer(String name, List<Neuron> neurons) {
        super(name, neurons);
    }
}
