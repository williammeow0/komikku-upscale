package eu.kanade.presentation.reader.settings

import android.text.format.Formatter
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import eu.kanade.tachiyomi.ui.reader.setting.ReaderSettingsScreenModel
import eu.kanade.tachiyomi.util.upscale.MangaUpscaler
import eu.kanade.tachiyomi.util.upscale.UpscaleModelRegistry
import tachiyomi.presentation.core.components.CheckboxItem
import tachiyomi.presentation.core.components.material.padding
import tachiyomi.presentation.core.util.collectAsState

@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun UpscaleSettingsPage(screenModel: ReaderSettingsScreenModel) {
    val context = LocalContext.current
    val enabled by screenModel.preferences.upscaleEnabled.collectAsState()
    val preloadNext by screenModel.preferences.upscalePreloadNext.collectAsState()
    val preloadCount by screenModel.preferences.upscalePreloadCount.collectAsState()
    val cacheLimitMb by screenModel.preferences.upscaleCacheLimitMb.collectAsState()
    val modelId by screenModel.preferences.upscaleModel.collectAsState()
    var cacheBytes by remember { mutableLongStateOf(MangaUpscaler.getCacheSizeBytes(context)) }
    var refreshTick by remember { mutableIntStateOf(0) }
    val allModels = remember(refreshTick) { UpscaleModelRegistry.allModels(context) }
    val currentModel = remember(modelId, refreshTick) { UpscaleModelRegistry.resolve(context, modelId) }
    val customDir = remember { UpscaleModelRegistry.customModelsDir(context).absolutePath }
    val deviceSummary = remember { MangaUpscaler.getDeviceSummary(context) }
    val gpuSummary = remember { MangaUpscaler.getGpuSummary(context) }
    val backendSummary = remember(modelId, enabled, refreshTick) {
        MangaUpscaler.getActiveBackendSummary(context)
    }

    CheckboxItem(
        label = "启用 AI 超分（全机型 NPU / GPU / CPU 自适应）",
        pref = screenModel.preferences.upscaleEnabled,
    )

    Surface(
        tonalElevation = 2.dp,
        shape = MaterialTheme.shapes.medium,
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = MaterialTheme.padding.medium, vertical = 4.dp),
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            Text(
                text = "当前设备与加速引擎",
                style = MaterialTheme.typography.titleSmall,
                color = MaterialTheme.colorScheme.primary,
            )
            Spacer(modifier = Modifier.height(4.dp))
            Text(
                text = "平台：$deviceSummary",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Text(
                text = "显卡：$gpuSummary",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Text(
                text = "后端：$backendSummary",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurface,
            )
        }
    }

    if (enabled) {
        CheckboxItem(
            label = "后台提前预超分后续页面（单页级缓存·翻页秒出）",
            pref = screenModel.preferences.upscalePreloadNext,
        )

        if (preloadNext) {
            Text(
                text = "提前预超分屏数（双页模式每屏 = 2 页）",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(horizontal = MaterialTheme.padding.medium, vertical = 2.dp),
            )
            val preloadOptions = listOf(
                2 to "2 屏",
                4 to "4 屏（推荐）",
                6 to "6 屏",
                8 to "8 屏",
            )
            FlowRow(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = MaterialTheme.padding.medium, vertical = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                preloadOptions.forEach { (count, label) ->
                    FilterChip(
                        selected = preloadCount == count,
                        onClick = { screenModel.preferences.upscalePreloadCount.set(count) },
                        label = { Text(label) },
                    )
                }
            }
        }

        HorizontalDivider(modifier = Modifier.padding(vertical = 8.dp))

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = MaterialTheme.padding.medium, vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(
                text = "超分模型（支持自定义 NCNN 导入）",
                style = MaterialTheme.typography.titleSmall,
                color = MaterialTheme.colorScheme.primary,
            )
            OutlinedButton(onClick = { refreshTick++ }) {
                Text("扫描自定义")
            }
        }

        allModels.forEach { model ->
            val selected = model.id == currentModel.id
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable { screenModel.preferences.upscaleModel.set(model.id) }
                    .padding(horizontal = MaterialTheme.padding.medium, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                RadioButton(
                    selected = selected,
                    onClick = { screenModel.preferences.upscaleModel.set(model.id) },
                )
                Column(modifier = Modifier.padding(start = 8.dp)) {
                    Text(
                        text = model.label,
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Text(
                        text = model.subtitle,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        Text(
            text = "自定义模型目录（放入成对 .param 与 .bin）：\n$customDir",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.padding(horizontal = MaterialTheme.padding.medium, vertical = 4.dp),
        )

        HorizontalDivider(modifier = Modifier.padding(vertical = 8.dp))

        Text(
            text = "高清页自动跳过阈值（短边像素）",
            style = MaterialTheme.typography.titleSmall,
            color = MaterialTheme.colorScheme.primary,
            modifier = Modifier.padding(horizontal = MaterialTheme.padding.medium, vertical = 4.dp),
        )

        val thresholds = listOf(
            1200 to "1200px",
            1600 to "1600px（推荐）",
            2000 to "2000px",
            0 to "始终超分",
        )
        FlowRow(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = MaterialTheme.padding.medium, vertical = 4.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            thresholds.forEach { (px, label) ->
                FilterChip(
                    selected = screenModel.preferences.upscaleMaxShortSide.collectAsState().value == px,
                    onClick = { screenModel.preferences.upscaleMaxShortSide.set(px) },
                    label = { Text(label) },
                )
            }
        }
    }

    Spacer(modifier = Modifier.height(8.dp))
    Text(
        text = "超分缓存策略（防软件体积膨胀）",
        style = MaterialTheme.typography.titleSmall,
        color = MaterialTheme.colorScheme.primary,
        modifier = Modifier.padding(horizontal = MaterialTheme.padding.medium, vertical = 4.dp),
    )
    val cachePolicies = listOf(
        0 to "仅本次阅读（退出自动清理·推荐）",
        100 to "最多 100 MB",
        256 to "最多 256 MB",
    )
    FlowRow(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = MaterialTheme.padding.medium, vertical = 4.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        cachePolicies.forEach { (mb, label) ->
            FilterChip(
                selected = cacheLimitMb == mb,
                onClick = {
                    screenModel.preferences.upscaleCacheLimitMb.set(mb)
                    MangaUpscaler.setCacheLimitMb(mb)
                },
                label = { Text(label) },
            )
        }
    }

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = MaterialTheme.padding.medium, vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(
            text = "超分缓存：${Formatter.formatShortFileSize(context, cacheBytes)}",
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        OutlinedButton(
            onClick = {
                MangaUpscaler.clearCache(context)
                cacheBytes = MangaUpscaler.getCacheSizeBytes(context)
            },
        ) {
            Text("清空缓存")
        }
    }
}
