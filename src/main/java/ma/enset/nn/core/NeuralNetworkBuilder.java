package ma.enset.nn.core;

import ma.enset.nn.activation.ActivationFunction;
import ma.enset.nn.layer.Layer;

import java.util.ArrayList;
import java.util.List;

/**
 * Builder : construit un réseau couche par couche, avec une fabrique de couches.
 */
public class NeuralNetworkBuilder {

    private enum LayerKind {
        INPUT, HIDDEN, OUTPUT
    }

    private record LayerSpec(LayerKind kind, String name, int size, ActivationFunction activation) {
    }

    private final LayerFactory layerFactory;
    private final List<LayerSpec> specifications = new ArrayList<>();
    private String name = "NeuralNetwork";
    private long seed = 42L;

    public NeuralNetworkBuilder() {
        this(new StandardLayerFactory());
    }

    public NeuralNetworkBuilder(LayerFactory layerFactory) {
        if (layerFactory == null) {
            throw new IllegalArgumentException("La fabrique de couches ne peut pas être nulle");
        }
        this.layerFactory = layerFactory;
    }

    public NeuralNetworkBuilder name(String name) {
        if (name == null || name.isBlank()) {
            throw new IllegalArgumentException("Le nom du réseau ne peut pas être vide");
        }
        this.name = name;
        return this;
    }

    public NeuralNetworkBuilder seed(long seed) {
        this.seed = seed;
        return this;
    }

    public NeuralNetworkBuilder inputLayer(String name, int size, ActivationFunction activation) {
        specifications.add(new LayerSpec(LayerKind.INPUT, name, size, activation));
        return this;
    }

    public NeuralNetworkBuilder hiddenLayer(String name, int size, ActivationFunction activation) {
        specifications.add(new LayerSpec(LayerKind.HIDDEN, name, size, activation));
        return this;
    }

    public NeuralNetworkBuilder outputLayer(String name, int size, ActivationFunction activation) {
        specifications.add(new LayerSpec(LayerKind.OUTPUT, name, size, activation));
        return this;
    }

    public NeuralNetwork build() {
        if (specifications.size() < 2) {
            throw new IllegalStateException("Le réseau doit contenir au moins une couche d'entrée et une couche de sortie");
        }
        if (specifications.get(0).kind() != LayerKind.INPUT) {
            throw new IllegalStateException("La première couche doit être une couche d'entrée");
        }
        if (specifications.get(specifications.size() - 1).kind() != LayerKind.OUTPUT) {
            throw new IllegalStateException("La dernière couche doit être une couche de sortie");
        }

        List<Layer> layers = new ArrayList<>();
        for (LayerSpec spec : specifications) {
            Layer layer = switch (spec.kind()) {
                case INPUT -> layerFactory.createInputLayer(spec.name(), spec.size(), spec.activation());
                case HIDDEN -> layerFactory.createHiddenLayer(spec.name(), spec.size(), spec.activation());
                case OUTPUT -> layerFactory.createOutputLayer(spec.name(), spec.size(), spec.activation());
            };
            layers.add(layer);
        }
        return new NeuralNetwork(name, layers, seed);
    }
}
