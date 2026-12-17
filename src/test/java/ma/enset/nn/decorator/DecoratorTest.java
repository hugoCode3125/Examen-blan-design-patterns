package ma.enset.nn.decorator;

import ma.enset.nn.activation.IdentityActivation;
import ma.enset.nn.activation.SigmoidActivation;
import ma.enset.nn.core.Connection;
import ma.enset.nn.core.NeuralNetwork;
import ma.enset.nn.core.NeuralNetworkBuilder;
import ma.enset.nn.core.Neuron;
import ma.enset.nn.layer.InputLayer;
import ma.enset.nn.layer.Layer;
import ma.enset.nn.layer.OutputLayer;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class DecoratorTest {

    private static final double EPSILON = 1e-9;

    @Test
    void statisticsDecoratorShouldComputeStatsAndDelegateToWrappedLayer() {
        Neuron source1 = new Neuron(0, "s1", new IdentityActivation(), 0.0);
        Neuron source2 = new Neuron(1, "s2", new IdentityActivation(), 0.0);
        source1.setOutput(2.0);
        source2.setOutput(4.0);
        Layer input = new InputLayer("Entree", List.of(source1, source2));

        Neuron output1 = new Neuron(0, "o1", new IdentityActivation(), 0.0);
        Neuron output2 = new Neuron(1, "o2", new IdentityActivation(), 0.0);
        Layer output = new OutputLayer("Sortie", List.of(output1, output2));
        new Connection(source1, output1, 1.0);
        new Connection(source2, output2, 1.0);

        StatisticsLayerDecorator statistics = new StatisticsLayerDecorator(output);
        LoggingLayerDecorator logging = new LoggingLayerDecorator(statistics);

        double[] result = logging.forward(new double[]{0.0, 0.0});

        assertArrayEquals(new double[]{2.0, 4.0}, result, EPSILON);
        assertEquals(1, statistics.getForwardCount());
        assertEquals(1, logging.getForwardCount());
        assertEquals(2.0, statistics.getLastMin(), EPSILON);
        assertEquals(4.0, statistics.getLastMax(), EPSILON);
        assertEquals(3.0, statistics.getLastAverage(), EPSILON);
        assertEquals("Sortie", logging.name());
        assertEquals(2, logging.size());
        assertSame(output, statistics.getDecorated());
        assertSame(statistics, logging.getDecorated());
        assertEquals(2, input.size());

        logging.forward(new double[]{0.0, 0.0});
        assertEquals(2, logging.getForwardCount());
        assertEquals(2, statistics.getForwardCount());
    }

    @Test
    void decoratorShouldBeAttachedDynamicallyToNetworkLayer() {
        NeuralNetwork network = new NeuralNetworkBuilder()
                .name("decorated-network")
                .seed(42L)
                .inputLayer("Entree", 2, new IdentityActivation())
                .hiddenLayer("Cachee", 1, new SigmoidActivation())
                .outputLayer("Sortie", 1, new IdentityActivation())
                .build();
        network.fit();
        List<Connection> connections = network.getConnections();
        connections.get(0).setWeight(0.5);
        connections.get(1).setWeight(0.25);
        connections.get(2).setWeight(1.0);
        network.getLayer(1).neurons().get(0).setBias(0.0);
        network.getLayer(2).neurons().get(0).setBias(0.0);

        Layer originalHidden = network.getLayer(1);
        StatisticsLayerDecorator[] statistics = new StatisticsLayerDecorator[1];
        Layer decorated = network.decorateLayer(1, layer -> {
            statistics[0] = new StatisticsLayerDecorator(layer);
            return new LoggingLayerDecorator(statistics[0]);
        });

        double expected = 1.0 / (1.0 + Math.exp(-1.0));
        double[] output = network.forward(new double[]{1.0, 2.0});

        assertEquals(expected, output[0], EPSILON);
        assertEquals(1, statistics[0].getForwardCount());
        assertEquals(expected, statistics[0].getLastAverage(), EPSILON);
        assertSame(originalHidden, statistics[0].getDecorated());
        assertSame(decorated, network.getLayer(1));
        assertEquals(1, network.getLayer(1).neurons().size());
    }

    @Test
    void decoratorShouldRejectNullLayer() {
        assertThrows(IllegalArgumentException.class, () -> new LayerDecorator(null) {
        });
    }
}
