package ma.enset.nn.core;

import ma.enset.nn.activation.IdentityActivation;
import ma.enset.nn.activation.SigmoidActivation;
import ma.enset.nn.activation.SoftmaxActivation;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class CoreModelTest {

    private static final double EPSILON = 1e-9;

    private NeuralNetwork buildNetwork(int inputSize, int hiddenSize, int outputSize) {
        return new NeuralNetworkBuilder()
                .name("test-network")
                .seed(42L)
                .inputLayer("Entree", inputSize, new IdentityActivation())
                .hiddenLayer("Cachee", hiddenSize, new SigmoidActivation())
                .outputLayer("Sortie", outputSize, new IdentityActivation())
                .build();
    }

    @Test
    void connectionShouldValidateInitialWeightInZeroOneRange() {
        Neuron source = new Neuron(0, "source", new IdentityActivation(), 0.0);
        Neuron destination = new Neuron(0, "destination", new SigmoidActivation(), 0.0);

        Connection connection = new Connection(source, destination, 0.42);
        assertEquals(0.42, connection.getWeight(), EPSILON);
        assertEquals(source, connection.getSource());
        assertEquals(destination, connection.getDestination());

        assertThrows(IllegalArgumentException.class, () -> new Connection(source, destination, -0.01));
        assertThrows(IllegalArgumentException.class, () -> new Connection(source, destination, 1.01));
        assertEquals(1, source.getOutgoingConnections().size());
        assertEquals(1, destination.getIncomingConnections().size());
    }

    @Test
    void neuronShouldComputeWeightedSumPlusBias() {
        Neuron source1 = new Neuron(0, "s1", new IdentityActivation(), 0.0);
        Neuron source2 = new Neuron(1, "s2", new IdentityActivation(), 0.0);
        Neuron destination = new Neuron(0, "d", new SigmoidActivation(), 0.5);
        source1.setOutput(2.0);
        source2.setOutput(3.0);

        Connection first = new Connection(source1, destination, 0.2);
        Connection second = new Connection(source2, destination, 0.4);

        assertEquals(0.2 * 2.0 + 0.4 * 3.0 + 0.5, destination.computeRawSum(), EPSILON);
        first.setWeight(0.6);
        second.setWeight(0.1);
        assertEquals(0.6 * 2.0 + 0.1 * 3.0 + 0.5, destination.computeRawSum(), EPSILON);
    }

    @Test
    void forwardPropagationShouldApplyWeightedSumsAndActivations() {
        NeuralNetwork network = buildNetwork(2, 1, 1);
        network.fit();

        List<Connection> connections = network.getConnections();
        assertEquals(3, connections.size());

        // Connexions entrée -> cachée : 0.5 et 0.25 ; cachée -> sortie : 1.0
        connections.get(0).setWeight(0.5);
        connections.get(1).setWeight(0.25);
        connections.get(2).setWeight(1.0);
        network.getLayer(1).neurons().get(0).setBias(0.0);
        network.getLayer(2).neurons().get(0).setBias(0.0);

        double[] output = network.forward(new double[]{1.0, 2.0});

        // Somme cachée = 1.0, sortie = sigmoid(1.0) * 1.0
        assertEquals(1.0 / (1.0 + Math.exp(-1.0)), output[0], EPSILON);
        assertEquals(1.0 / (1.0 + Math.exp(-1.0)), network.getLayer(1).neurons().get(0).getOutput(), EPSILON);
    }

    @Test
    void softmaxOutputLayerShouldApplyVectorWiseActivation() {
        NeuralNetwork network = new NeuralNetworkBuilder()
                .name("softmax-network")
                .seed(1L)
                .inputLayer("Entree", 2, new IdentityActivation())
                .outputLayer("Sortie", 2, new SoftmaxActivation())
                .build();
        network.fit();

        List<Connection> connections = network.getConnections();
        // source 0 -> dest 0 (1), source 0 -> dest 1 (0), source 1 -> dest 0 (0), source 1 -> dest 1 (1)
        connections.get(0).setWeight(1.0);
        connections.get(1).setWeight(0.0);
        connections.get(2).setWeight(0.0);
        connections.get(3).setWeight(1.0);
        for (Neuron neuron : network.getLayer(1).neurons()) {
            neuron.setBias(0.0);
        }

        double[] output = network.forward(new double[]{1.0, 2.0});

        double expectedFirst = 1.0 / (1.0 + Math.exp(1.0));
        double expectedSecond = Math.exp(1.0) / (1.0 + Math.exp(1.0));
        assertEquals(expectedFirst, output[0], EPSILON);
        assertEquals(expectedSecond, output[1], EPSILON);
        assertEquals(1.0, output[0] + output[1], EPSILON);
    }

    @Test
    void builderShouldRejectInvalidArchitectures() {
        LayerFactory factory = new StandardLayerFactory();

        assertThrows(IllegalStateException.class, () -> new NeuralNetworkBuilder(factory).build());
        assertThrows(IllegalArgumentException.class, () -> new NeuralNetworkBuilder(null));
        assertThrows(IllegalArgumentException.class,
                () -> factory.createInputLayer("Entree", 0, new IdentityActivation()));
        assertThrows(IllegalArgumentException.class,
                () -> factory.createHiddenLayer("Cachee", 2, null));

        assertThrows(IllegalStateException.class, () -> new NeuralNetworkBuilder(factory)
                .inputLayer("Entree", 2, new IdentityActivation())
                .build());

        assertThrows(IllegalStateException.class, () -> new NeuralNetworkBuilder(factory)
                .hiddenLayer("Cachee", 2, new SigmoidActivation())
                .outputLayer("Sortie", 1, new IdentityActivation())
                .build());

        assertThrows(IllegalStateException.class, () -> new NeuralNetworkBuilder(factory)
                .inputLayer("Entree", 2, new IdentityActivation())
                .hiddenLayer("Cachee", 2, new SigmoidActivation())
                .build());

        assertThrows(IllegalArgumentException.class, () -> new NeuralNetworkBuilder(factory)
                .name("   "));

        assertThrows(IllegalArgumentException.class, () -> new NeuralNetworkBuilder(factory)
                .inputLayer("Entree", 2, new IdentityActivation())
                .hiddenLayer("Cachee", 2, new SoftmaxActivation())
                .outputLayer("Sortie", 2, new SoftmaxActivation())
                .build());
    }

    @Test
    void builderShouldCreateConfiguredLayersAndConnections() {
        NeuralNetwork network = buildNetwork(3, 5, 2);
        assertEquals("test-network", network.getName());
        assertEquals(3, network.getLayers().size());
        assertEquals(3, network.getLayer(0).size());
        assertEquals(5, network.getLayer(1).size());
        assertEquals(2, network.getLayer(2).size());
        assertEquals(0, network.getConnectionCount());
        assertEquals("Construction", network.getStateName());

        network.fit();
        assertEquals(3 * 5 + 5 * 2, network.getConnectionCount());
        assertEquals("Training", network.getStateName());
        assertNotNull(network.getConnections().get(0));
        assertTrue(network.getConnections().stream()
                .allMatch(connection -> connection.getWeight() >= 0.0 && connection.getWeight() <= 1.0));
    }
}
