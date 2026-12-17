package ma.enset.nn.layer;

import ma.enset.nn.core.Neuron;

import java.util.List;

/**
 * Couche cachée : calcule ses sorties à partir des neurones de la couche précédente.
 */
public class HiddenLayer extends AbstractComputingLayer {

    public HiddenLayer(String name, List<Neuron> neurons) {
        super(name, neurons);
    }
}
