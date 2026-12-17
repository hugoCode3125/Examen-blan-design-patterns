package ma.enset.nn.decorator;

import ma.enset.nn.core.Neuron;
import ma.enset.nn.layer.Layer;

import java.util.List;

/**
 * Décorateur abstrait : implémente Layer et enveloppe une autre couche.
 */
public abstract class LayerDecorator implements Layer {

    protected final Layer decorated;

    protected LayerDecorator(Layer decorated) {
        if (decorated == null) {
            throw new IllegalArgumentException("La couche à décorer ne peut pas être nulle");
        }
        this.decorated = decorated;
    }

    @Override
    public String name() {
        return decorated.name();
    }

    @Override
    public List<Neuron> neurons() {
        return decorated.neurons();
    }

    @Override
    public double[] forward(double[] input) {
        return decorated.forward(input);
    }

    @Override
    public double[] lastOutput() {
        return decorated.lastOutput();
    }

    @Override
    public int size() {
        return decorated.size();
    }

    public Layer getDecorated() {
        return decorated;
    }
}
