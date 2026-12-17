package ma.enset.nn.core;

import ma.enset.nn.activation.ActivationFunction;
import ma.enset.nn.layer.HiddenLayer;
import ma.enset.nn.layer.InputLayer;
import ma.enset.nn.layer.Layer;
import ma.enset.nn.layer.OutputLayer;

import java.util.ArrayList;
import java.util.List;

/**
 * Fabrique standard des couches : chaque neurone reçoit son indice, son nom et sa fonction d'activation.
 */
public class StandardLayerFactory implements LayerFactory {

    @Override
    public Layer createInputLayer(String name, int size, ActivationFunction activation) {
        ensureNotVectorWise(activation, "d'entrée");
        return new InputLayer(name, createNeurons(size, activation));
    }

    @Override
    public Layer createHiddenLayer(String name, int size, ActivationFunction activation) {
        ensureNotVectorWise(activation, "cachée");
        return new HiddenLayer(name, createNeurons(size, activation));
    }

    @Override
    public Layer createOutputLayer(String name, int size, ActivationFunction activation) {
        return new OutputLayer(name, createNeurons(size, activation));
    }

    /**
     * Les fonctions vectorielles comme Softmax ne sont supportées que sur la couche de sortie.
     */
    private void ensureNotVectorWise(ActivationFunction activation, String layerType) {
        if (activation != null && activation.isVectorWise()) {
            throw new IllegalArgumentException(
                    "La fonction " + activation.name() + " est réservée à la couche de sortie, "
                            + "elle ne peut pas être utilisée sur une couche " + layerType);
        }
    }

    private List<Neuron> createNeurons(int size, ActivationFunction activation) {
        if (size <= 0) {
            throw new IllegalArgumentException("Une couche doit contenir au moins un neurone");
        }
        if (activation == null) {
            throw new IllegalArgumentException("La fonction d'activation ne peut pas être nulle");
        }
        List<Neuron> neurons = new ArrayList<>();
        for (int i = 0; i < size; i++) {
            neurons.add(new Neuron(i, "n" + (i + 1), activation, 0.0));
        }
        return neurons;
    }
}
